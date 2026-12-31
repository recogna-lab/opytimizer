import copy
import functools
from abc import ABC, abstractmethod
from typing import Any, List, Tuple, Union

import numpy as np
from typing_extensions import Literal

import opytimizer.utils.exception as e
from opytimizer.core import Environment
from opytimizer.core.agent import Agent
from opytimizer.utils import cuda

# Variation operators of a single variable, where `u` is uniform in [0, 1)
_VARIATION_SRC = r"""
// Child of the simulated binary crossover next to the lowest or the highest parent
template <typename T>
__device__ inline T sbx_child(T x1, T x2, T lb, T ub, T eta, T u, bool highest) {
    const T low = x1 < x2 ? x1 : x2, high = x1 < x2 ? x2 : x1;
    const T diff = high - low;
    const T delta = diff > (T) 1e-14 ? diff : (T) 1e-14;
    const T room = highest ? ub - high : low - lb;

    const T alpha = (T) 2 - pow((T) 1 + (T) 2 * room / delta, -(eta + (T) 1));
    T base = u * alpha;
    if (base > (T) 1) base = (T) 1 / ((T) 2 - base);
    const T spread = pow(base > (T) 1e-14 ? base : (T) 1e-14, (T) 1 / (eta + (T) 1));

    const T child = (T) 0.5 * ((low + high) + (highest ? spread : -spread) * delta);
    return child < lb ? lb : (child > ub ? ub : child);
}

template <typename T>
__device__ inline T polynomial_mutation(T x, T lb, T ub, T eta, T u) {
    const T range = ub - lb;
    const T scale = range > (T) 1e-14 ? range : (T) 1e-14;
    const bool down = u <= (T) 0.5;

    T room = (T) 1 - (down ? x - lb : ub - x) / scale;
    room = pow(room > (T) 0 ? room : (T) 0, eta + (T) 1);
    const T v = (T) 2 * (down ? u : (T) 1 - u);
    T base = v + ((T) 1 - v) * room;
    base = pow(base > (T) 1e-14 ? base : (T) 1e-14, (T) 1 / (eta + (T) 1));

    const T child = x + (down ? base - (T) 1 : (T) 1 - base) * range;
    return child < lb ? lb : (child > ub ? ub : child);
}
"""

# HELPER FUNCTIONS


def _align_bounds(bounds: Any, ref_shape: Tuple[int, ...], xp: Any) -> Any:
    """Aligns boundary tensors (lb/ub) to match the target reference shape."""
    if bounds is None or isinstance(bounds, (int, float)):
        return bounds
    bounds = xp.asarray(bounds)
    if bounds.ndim == 0 or bounds.shape == ref_shape:
        return bounds

    if len(ref_shape) == 3:
        pop, d, k = ref_shape
        if bounds.ndim == 1:
            return bounds.reshape(1, d, 1)
        elif bounds.ndim == 2:
            if bounds.shape == (d, k):
                return bounds.reshape(1, d, k)
            elif bounds.shape == (pop, d):
                return bounds.reshape(pop, d, 1)
            elif bounds.shape == (1, d):
                return bounds.reshape(1, d, 1)
    elif len(ref_shape) == 2:
        pop, d = ref_shape
        if bounds.ndim == 1:
            return bounds.reshape(1, d)
        elif bounds.ndim == 2:
            if bounds.shape == (d, 1) or bounds.shape == (1, d):
                return bounds.reshape(1, d)
    return bounds


def _stack_bounds(agents: List[Agent]) -> Tuple[np.ndarray, np.ndarray]:
    """Stacks the bounds of the agents to match their flattened positions.

    There is one bound per variable, which is shared by all of its dimensions.
    """
    n_dimensions = agents[0].position.size // agents[0].lb.size
    LB = np.stack([a.lb.ravel() for a in agents])
    UB = np.stack([a.ub.ravel() for a in agents])
    return np.repeat(LB, n_dimensions, axis=1), np.repeat(UB, n_dimensions, axis=1)


def _use_fused_kernels(env: Environment, X: Any) -> bool:
    """Checks if an operator can run as a fused CUDA kernel over `X`."""
    return env.use_cuda and X.dtype in (np.float32, np.float64)


def _cast_bounds(bounds: Any, dtype: Any) -> Any:
    """Casts boundary tensors, as fused kernels need arrays of a single type."""
    return bounds.astype(dtype, copy=False) if hasattr(bounds, "astype") else bounds


@functools.lru_cache(maxsize=None)
def _get_variation_kernel(xp: Any, name: str) -> Any:
    """Returns (and memoizes, per array module) a fused variation operator."""
    active = """
        const bool active = gate < rate && gene < gene_rate
            && fabs(x1 - x2) > (T) 1e-14 && lb != ub;
    """
    in_params, out_params, operation = {
        "sbx_pair": (
            "T x1, T x2, T lb, T ub, T gate, T gene, T u, T swap, "
            "T eta, T rate, T gene_rate",
            "T c1, T c2",
            active
            + """
            c1 = x1;
            c2 = x2;
            if (active) {
                const T low = sbx_child<T>(x1, x2, lb, ub, eta, u, false);
                const T high = sbx_child<T>(x1, x2, lb, ub, eta, u, true);
                c1 = swap <= (T) 0.5 ? high : low;
                c2 = swap <= (T) 0.5 ? low : high;
            }
            """,
        ),
        "sbx_single": (
            "T x1, T x2, T lb, T ub, T gate, T gene, T u, "
            "T eta, T rate, T gene_rate",
            "T c1",
            active
            + """
            c1 = active
                ? sbx_child<T>(x1, x2, lb, ub, eta, u, gene < (T) 0.5 * gene_rate)
                : x1;
            """,
        ),
        "polynomial": (
            "T x, T lb, T ub, T gene, T u, T eta, T rate",
            "T y",
            """
            y = gene < rate && lb != ub
                ? polynomial_mutation<T>(x, lb, ub, eta, u)
                : x;
            """,
        ),
    }[name]

    return xp.ElementwiseKernel(
        in_params,
        out_params,
        operation,
        name=f"opytimizer_{name}",
        preamble=_VARIATION_SRC,
    )


# BASE ABSTRACT CLASSES


class BaseCrossover(ABC):
    """Abstract base class for CPU crossover operators handling Agent objects."""

    def __init__(self, rate: float = 1.0, n_offspring: int = 2) -> None:
        self.rate = rate
        self.n_offspring = n_offspring

    def _return_offspring(
        self, children1: Union[Agent, List[Agent]], children2: Union[Agent, List[Agent]]
    ) -> Union[List[Agent], Tuple[List[Agent], List[Agent]]]:
        """Returns one or both children according to `n_offspring` (single-pair calls)."""
        if self.n_offspring == 1:
            return children1
        else:
            return children1, children2

    @property
    def rate(self) -> float:
        return self._rate

    @rate.setter
    def rate(self, value: Union[float, int]) -> None:
        if not isinstance(value, (float, int)):
            raise e.TypeError("Crossover rate should be a float or an int")
        if value < 0.0 or value > 1.0:
            raise e.ValueError("Crossover rate should be in interval [0.0, 1.0]")
        self._rate = value

    @property
    def n_offspring(self) -> int:
        return self._n_offspring

    @n_offspring.setter
    def n_offspring(self, n: int) -> None:
        if not isinstance(n, int):
            raise e.TypeError("`n_offspring` should be an integer.")
        if n not in (1, 2):
            raise e.ValueError("Error: `n_offspring` possible values are: {1, 2}")

        self._n_offspring = n

    @abstractmethod
    def __call__(self, parent1, parent2, *args, **kwargs):
        pass


class ContinuousCrossover(BaseCrossover):
    """Abstract base class for continuous space CPU crossovers."""

    def __init__(self, rate: float, gene_rate: float = 0.5, n_offspring: int = 2):
        super().__init__(rate, n_offspring)

        self.gene_rate = gene_rate

    @property
    def gene_rate(self) -> float:
        return self._gene_rate

    @gene_rate.setter
    def gene_rate(self, value: Union[float, int]) -> None:
        if not isinstance(value, (float, int)):
            raise e.TypeError("Gene rate should be a float or an int")
        if value < 0.0 or value > 1.0:
            raise e.ValueError("Gene rate should be in interval [0.0, 1.0]")

        self._gene_rate = value


class BaseMutation(ABC):
    """Abstract base class for CPU mutation operators handling Agent objects."""

    def __init__(self, rate: float = 0.025):
        self.rate = rate

    @property
    def rate(self) -> float:
        return self._rate

    @rate.setter
    def rate(self, value: float) -> None:
        if not isinstance(value, float):
            raise e.TypeError("Mutation rate should be a float")
        if value < 0.0 or value > 1.0:
            raise e.ValueError("Mutation rate should be in interval [0.0, 1.0]")

        self._rate = value

    @abstractmethod
    def __call__(self, agent, *args, **kwargs):
        pass


# CPU OPERATORS


class ArithmeticCrossover(ContinuousCrossover):
    """Arithmetic crossover for real-valued vectors operating on Agents (CPU)."""

    def __init__(self, rate: float = 1.0, gene_rate: float = 1.0, n_offspring: int = 2):
        super().__init__(rate, gene_rate, n_offspring)

    def _arithmetic_positions(self, P1, P2):
        """Blends each active gene of the parents with a random weight `alpha`."""
        active = np.random.random(P1.shape) < self.gene_rate
        alpha = np.random.random(P1.shape)
        C1 = np.where(active, alpha * P1 + (1.0 - alpha) * P2, P1)
        C2 = np.where(active, alpha * P2 + (1.0 - alpha) * P1, P2)
        return C1, C2

    def __call__(
        self, parent1: Union[Agent, List[Agent]], parent2: Union[Agent, List[Agent]]
    ) -> Union[Agent, List[Agent]]:
        """Applies the crossover to a pair or to a batch of pairs of parents.

        Args:
            parent1: First parent (or list of first parents).
            parent2: Second parent (or list of second parents).

        Returns:
            (Union[Agent, List[Agent]]): For a batch, the list `children1 + children2`
                (two children per pair); otherwise, see `_return_offspring`.

        """

        is_batch = isinstance(parent1, list)

        p1_list = parent1 if is_batch else [parent1]
        p2_list = parent2 if is_batch else [parent2]
        pop = len(p1_list)

        children1 = [copy.copy(p) for p in p1_list]
        children2 = [copy.copy(p) for p in p2_list]

        P1 = np.stack([p.position.ravel() for p in p1_list])
        P2 = np.stack([p.position.ravel() for p in p2_list])
        LB, UB = _stack_bounds(p1_list)

        # Pairs that skip the crossover (probability 1 - rate) copy their parents
        gate = (np.random.random((pop,)) < self.rate)[:, None]
        C1, C2 = self._arithmetic_positions(P1, P2)

        C1 = np.clip(np.where(gate, C1, P1), LB, UB)
        C2 = np.clip(np.where(gate, C2, P2), LB, UB)

        if is_batch:
            for idx in range(pop):
                children1[idx].position = C1[idx].reshape(p1_list[idx].position.shape)
                children2[idx].position = C2[idx].reshape(p2_list[idx].position.shape)
            return children1 + children2

        children1[0].position = C1[0].reshape(parent1.position.shape)
        children2[0].position = C2[0].reshape(parent2.position.shape)
        return self._return_offspring(children1, children2)


class GaussianMutation(BaseMutation):
    """Gaussian mutation for real-valued vectors operating on Agents (CPU)."""

    def __init__(self, rate: float = 0.025, std: float = 0.1):
        super().__init__(rate=rate)
        self.std = std

    def _gaussian_positions(self, X, LB, UB):
        """Adds clipped Gaussian noise to each gene with probability `rate`."""
        active = (np.random.random(X.shape) < self.rate) & (LB != UB)
        noise = np.random.normal(0.0, self.std, X.shape)
        X_new = np.clip(X + noise, LB, UB)
        return np.where(active, X_new, X)

    def __call__(self, agent: Union[Agent, List[Agent]]) -> Union[Agent, List[Agent]]:
        """Mutates an agent (returning a copy) or a list of agents (in place).

        Args:
            agent: Agent or list of agents to be mutated.

        Returns:
            (Union[Agent, List[Agent]]): The mutated agent(s).

        """

        is_batch = isinstance(agent, list)

        agents = agent if is_batch else [agent]

        X = np.stack([a.position.ravel() for a in agents])
        LB, UB = _stack_bounds(agents)

        X_new = self._gaussian_positions(X, LB, UB)

        if is_batch:
            for idx, a in enumerate(agents):
                a.position = X_new[idx].reshape(a.position.shape)
            return agents

        mutant = copy.copy(agents[0])
        mutant.position = X_new[0].reshape(agents[0].position.shape)

        return mutant


class SBXCrossover(ContinuousCrossover):
    """Simulated Binary Crossover (SBX) operating on Agents (CPU).

    Follows the bounded SBX of Deb's NSGA-II reference implementation.

    References:
        K. Deb and R. B. Agrawal, "Simulated binary crossover for continuous search
        space," Complex Systems, vol. 9, no. 2, pp. 115-148, 1995.

    """

    def __init__(
        self,
        eta: int = 20,
        rate: float = 1.0,
        gene_rate: float = 0.5,
        n_offspring: int = 2,
    ):
        """Initialization method.

        Args:
            eta: Distribution index (larger values keep children closer to parents).
            rate: Probability of applying the crossover to a pair of parents.
            gene_rate: Probability of recombining each variable of a pair. The
                standard value (0.5) preserves building blocks; recombining every
                variable (1.0) severely slows down convergence.
            n_offspring: Number of children returned by a single-pair call.

        """

        super().__init__(rate, gene_rate, n_offspring)
        self.eta = eta

    def _sbx_positions(self, p1, p2, lb, ub):
        """Computes the SBX children of two parent matrices of shape (pop, n_vars)."""
        # Identical genes and fixed variables (lb == ub) are left untouched
        active = (
            (np.random.random(p1.shape) < self.gene_rate)
            & (np.abs(p1 - p2) > 1e-14)
            & (lb != ub)
        )
        y1 = np.minimum(p1, p2)
        y2 = np.maximum(p1, p2)
        delta = np.maximum(y2 - y1, 1e-14)
        rand = np.random.random(p1.shape)
        exp = 1.0 / (self.eta + 1.0)

        # Spread factor of the child near y1, bounded by the distance to `lb`
        beta1 = 1.0 + 2.0 * (y1 - lb) / delta
        alpha1 = 2.0 - np.power(beta1, -(self.eta + 1.0))
        betaq1 = np.where(
            rand <= 1.0 / alpha1,
            np.power(np.maximum(rand * alpha1, 1e-14), exp),
            np.power(np.maximum(1.0 / (2.0 - rand * alpha1), 1e-14), exp),
        )
        c1 = np.clip(0.5 * ((y1 + y2) - betaq1 * delta), lb, ub)

        # Spread factor of the child near y2, bounded by the distance to `ub`
        beta2 = 1.0 + 2.0 * (ub - y2) / delta
        alpha2 = 2.0 - np.power(beta2, -(self.eta + 1.0))
        betaq2 = np.where(
            rand <= 1.0 / alpha2,
            np.power(np.maximum(rand * alpha2, 1e-14), exp),
            np.power(np.maximum(1.0 / (2.0 - rand * alpha2), 1e-14), exp),
        )
        c2 = np.clip(0.5 * ((y1 + y2) + betaq2 * delta), lb, ub)

        # Randomly assigns each recombined gene to one of the two children
        swap = np.random.random(p1.shape) <= 0.5
        final1 = np.where(swap, c2, c1)
        final2 = np.where(swap, c1, c2)

        return np.where(active, final1, p1), np.where(active, final2, p2)

    def __call__(
        self, parent1: Union[Agent, List[Agent]], parent2: Union[Agent, List[Agent]]
    ) -> Union[Agent, List[Agent]]:
        """Applies the SBX to a pair or to a batch of pairs of parents.

        Args:
            parent1: First parent (or list of first parents).
            parent2: Second parent (or list of second parents).

        Returns:
            (Union[Agent, List[Agent]]): For a batch, the list `children1 + children2`
                (two children per pair); otherwise, see `_return_offspring`.

        """

        is_batch = isinstance(parent1, list)

        p1_list = parent1 if is_batch else [parent1]
        p2_list = parent2 if is_batch else [parent2]
        pop = len(p1_list)

        children1 = [copy.copy(p) for p in p1_list]
        children2 = [copy.copy(p) for p in p2_list]

        P1 = np.stack([p.position.ravel() for p in p1_list])
        P2 = np.stack([p.position.ravel() for p in p2_list])
        LB, UB = _stack_bounds(p1_list)

        # Pairs that skip the crossover (probability 1 - rate) copy their parents
        gate = (np.random.random((pop,)) < self.rate)[:, None]
        C1, C2 = self._sbx_positions(P1, P2, LB, UB)

        C1 = np.where(gate, C1, P1)
        C2 = np.where(gate, C2, P2)

        if is_batch:
            for idx in range(pop):
                children1[idx].position = C1[idx].reshape(p1_list[idx].position.shape)
                children2[idx].position = C2[idx].reshape(p2_list[idx].position.shape)
            return children1 + children2
        else:
            children1[0].position = C1[0].reshape(parent1.position.shape)
            children2[0].position = C2[0].reshape(parent2.position.shape)
            return self._return_offspring(children1, children2)


class OnePointCrossover(BaseCrossover):
    """One-point crossover operating on Agents (CPU)."""

    def __init__(self, rate: float = 1.0, n_offspring: int = 2):
        super().__init__(rate, n_offspring)

    def _one_point_positions(self, P1, P2, LB, UB):
        """Swaps the tails of each pair after a random cut point in [1, n_vars)."""
        pop, n_vars = P1.shape
        points = np.random.randint(1, n_vars, size=(pop, 1))
        idx = np.arange(n_vars)[None, :]
        mask = idx < points

        C1 = np.clip(np.where(mask, P1, P2), LB, UB)
        C2 = np.clip(np.where(mask, P2, P1), LB, UB)
        return C1, C2

    def __call__(
        self, parent1: Union[Agent, List[Agent]], parent2: Union[Agent, List[Agent]]
    ) -> Union[Agent, List[Agent]]:
        is_batch = isinstance(parent1, list)

        p1_list = parent1 if is_batch else [parent1]
        p2_list = parent2 if is_batch else [parent2]
        pop = len(p1_list)

        children1 = [copy.copy(p) for p in p1_list]
        children2 = [copy.copy(p) for p in p2_list]

        P1 = np.stack([p.position.ravel() for p in p1_list])
        P2 = np.stack([p.position.ravel() for p in p2_list])
        LB, UB = _stack_bounds(p1_list)

        n_vars = P1.shape[1]
        gate = (np.random.random((pop,)) < self.rate)[:, None]

        # A single variable has no cut point, so the parents are copied
        if n_vars > 1:
            C1, C2 = self._one_point_positions(P1, P2, LB, UB)
        else:
            C1, C2 = P1, P2

        C1 = np.where(gate, C1, P1)
        C2 = np.where(gate, C2, P2)

        if is_batch:
            for idx in range(pop):
                children1[idx].position = C1[idx].reshape(p1_list[idx].position.shape)
                children2[idx].position = C2[idx].reshape(p2_list[idx].position.shape)
            return children1 + children2

        children1[0].position = C1[0].reshape(parent1.position.shape)
        children2[0].position = C2[0].reshape(parent2.position.shape)
        return self._return_offspring(children1, children2)


class BitFlipMutation(BaseMutation):
    """Bit flip mutation for binary vectors operating on Agents (CPU)."""

    def __init__(self, rate: float = 0.025):

        super().__init__(rate)

    def _bitflip_positions(self, X):
        """Flips each bit with probability `rate`."""
        active = np.random.random(X.shape) < self.rate
        return np.where(active, 1 - X, X)

    def __call__(self, agent: Union[Agent, List[Agent]]) -> Union[Agent, List[Agent]]:
        is_batch = isinstance(agent, list)

        agents = agent if is_batch else [agent]

        X = np.stack([a.position.ravel() for a in agents])
        X_new = self._bitflip_positions(X)

        if is_batch:
            for idx, a in enumerate(agents):
                a.position = X_new[idx].reshape(a.position.shape)
            return agents

        mutant = copy.copy(agents[0])
        mutant.position = X_new[0].reshape(agents[0].position.shape)
        return mutant


class PolynomialMutation(BaseMutation):
    """Polynomial mutation for real-valued vectors operating on Agents (CPU).

    Follows the bounded polynomial mutation of Deb's NSGA-II reference implementation.

    """

    def __init__(self, eta: int = 20, rate: float = 1 / 30):
        """Initialization method.

        Args:
            eta: Distribution index (larger values yield smaller perturbations).
            rate: Probability of mutating each variable (usually 1 / n_variables).

        """

        super().__init__(rate)
        self.eta = eta

    @property
    def eta(self) -> int:
        return self._eta

    @eta.setter
    def eta(self, eta: int) -> None:
        if not isinstance(eta, int):
            raise e.TypeError("`eta` should be an integer")
        if eta <= 0:
            raise e.ValueError("`eta` should be higher than 0")
        self._eta = eta

    def _pm_positions(self, x, lb, ub):
        """Applies the polynomial mutation to a matrix of shape (pop, n_vars)."""
        active = (np.random.random(x.shape) < self.rate) & (lb != ub)
        # Normalized distances to the lower / upper bounds, which bound the step
        delta1 = (x - lb) / np.maximum(ub - lb, 1e-14)
        delta2 = (ub - x) / np.maximum(ub - lb, 1e-14)
        rand = np.random.random(x.shape)
        exp = 1.0 / (self.eta + 1.0)

        val_lo = 2.0 * rand + (1.0 - 2.0 * rand) * np.power(
            np.maximum(1.0 - delta1, 0.0), self.eta + 1.0
        )
        dq_lo = np.power(np.maximum(val_lo, 1e-14), exp) - 1.0

        val_hi = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * np.power(
            np.maximum(1.0 - delta2, 0.0), self.eta + 1.0
        )
        dq_hi = 1.0 - np.power(np.maximum(val_hi, 1e-14), exp)

        # rand <= 0.5 moves towards the lower bound, otherwise towards the upper one
        deltaq = np.where(rand <= 0.5, dq_lo, dq_hi)
        x_new = np.clip(x + deltaq * (ub - lb), lb, ub)
        return np.where(active, x_new, x)

    def __call__(self, agent: Union[Agent, List[Agent]]) -> Union[Agent, List[Agent]]:
        """Mutates an agent (returning a copy) or a list of agents (in place).

        Args:
            agent: Agent or list of agents to be mutated.

        Returns:
            (Union[Agent, List[Agent]]): The mutated agent(s).

        """

        is_batch = isinstance(agent, list)

        agents = agent if is_batch else [agent]

        X = np.stack([a.position.ravel() for a in agents])
        LB, UB = _stack_bounds(agents)

        X_new = self._pm_positions(X, LB, UB)

        if is_batch:
            for idx, a in enumerate(agents):
                a.position = X_new[idx].reshape(a.position.shape)
            return agents

        mutant = copy.copy(agents[0])
        mutant.position = X_new[0].reshape(agents[0].position.shape)
        return mutant


# TENSORIZED GPU OPERATORS


class ArithmeticCrossoverTensor:
    """
    Highly parallelized Arithmetic Crossover executing on GPU or Tensor CPU arrays.
    """

    def __init__(self, env: Environment, rate: float = 1.0, gene_rate: float = 1.0):
        self.env = env
        self.rate = rate
        self.gene_rate = gene_rate

    def __call__(self, X1: Any, X2: Any, lb: Any, ub: Any) -> Tuple[Any, Any]:
        """
        Args:
            X1, X2: Coordinate tensors of shape (N, D) or (N, D, K).
            lb, ub: Boundary constraint tensors.
        Returns:
            Tuple of generated offspring tensors (C1, C2) matching input shapes.
        """
        xp = self.env.xp
        pop = X1.shape[0]
        lb = _align_bounds(lb, X1.shape, xp)
        ub = _align_bounds(ub, X1.shape, xp)

        gate_shape = (pop,) + (1,) * (X1.ndim - 1)
        gate = xp.random.random(gate_shape) < self.rate
        active = xp.random.random(X1.shape) < self.gene_rate
        alpha = xp.random.random(X1.shape)

        C1_pos = xp.where(active, alpha * X1 + (1.0 - alpha) * X2, X1)
        C2_pos = xp.where(active, alpha * X2 + (1.0 - alpha) * X1, X2)

        C1 = xp.clip(xp.where(gate, C1_pos, X1), lb, ub)
        C2 = xp.clip(xp.where(gate, C2_pos, X2), lb, ub)
        return C1, C2


class GaussianMutationTensor:
    """
    Fully vectorized Gaussian Mutation running directly on GPU or Tensor CPU arrays.
    """

    def __init__(self, env: Environment, rate: float = 0.025, std: float = 0.1):
        self.env = env
        self.rate = rate
        self.std = std

    def __call__(self, X: Any, lb: Any, ub: Any) -> Any:
        """
        Args:
            X: Matrix coordinate tensor of shape (N, D) or (N, D, K).
            lb, ub: Boundary constraint tensors.
        Returns:
            Mutated coordinate tensor matching input shape.
        """
        xp = self.env.xp
        lb = _align_bounds(lb, X.shape, xp)
        ub = _align_bounds(ub, X.shape, xp)

        active = (xp.random.random(X.shape) < self.rate) & (lb != ub)
        noise = xp.random.normal(0.0, self.std, X.shape)
        X_new = xp.clip(X + noise, lb, ub)

        return xp.where(active, X_new, X)


class SBXCrossoverTensor:
    """
    Simulated Binary Crossover (SBX) re-architected for tensorized operations.
    """

    def __init__(
        self,
        env: Environment,
        eta: int = 20,
        rate: float = 1.0,
        gene_rate: float = 0.5,
        n_offspring: int = 2,
    ):
        """Initialization method.

        Args:
            env: Environment whose array module (numpy / cupy) runs the operator.
            eta: Distribution index (larger values keep children closer to parents).
            rate: Probability of applying the crossover to a pair of parents.
            gene_rate: Probability of recombining each variable of a pair. The
                standard value (0.5) preserves building blocks; recombining every
                variable (1.0) severely slows down convergence.
            n_offspring: Number of children per pair of parents (1 or 2). A single
                child costs half of the computation.

        """

        self.env = env
        self.eta = eta
        self.rate = rate
        self.gene_rate = gene_rate
        self.n_offspring = n_offspring

    def _single_child(self, X1: Any, X2: Any, lb: Any, ub: Any, gate: Any) -> Any:
        """Creates one of the two children of each pair, chosen gene by gene."""
        xp = self.env.xp

        gene = xp.random.random(X1.shape)
        active = (gene < self.gene_rate) & (xp.abs(X1 - X2) > 1e-14) & (lb != ub)
        # Half of the recombined genes come from the child near the highest parent
        highest = gene < 0.5 * self.gene_rate

        y1 = xp.minimum(X1, X2)
        y2 = xp.maximum(X1, X2)
        delta = xp.maximum(y2 - y1, 1e-14)

        room = xp.where(highest, ub - y2, y1 - lb)
        alpha = 2.0 - xp.power(1.0 + 2.0 * room / delta, -(self.eta + 1.0))
        base = xp.random.random(X1.shape) * alpha
        base = xp.where(base <= 1.0, base, 1.0 / (2.0 - base))
        betaq = xp.power(xp.maximum(base, 1e-14), 1.0 / (self.eta + 1.0))

        child = 0.5 * ((y1 + y2) + xp.where(highest, betaq, -betaq) * delta)
        return xp.where(gate & active, xp.clip(child, lb, ub), X1)

    def _fused_call(self, X1: Any, X2: Any, lb: Any, ub: Any) -> Any:
        """Runs the operator in a single CUDA kernel, in the precision of `X1`."""
        xp = self.env.xp.__wrapped__
        dtype = X1.dtype

        gate = xp.random.random((X1.shape[0],) + (1,) * (X1.ndim - 1), dtype)
        name, n_draws = ("sbx_single", 2) if self.n_offspring == 1 else ("sbx_pair", 3)
        draws = [xp.random.random(X1.shape, dtype) for _ in range(n_draws)]

        return _get_variation_kernel(xp, name)(
            X1,
            X2.astype(dtype, copy=False),
            _cast_bounds(lb, dtype),
            _cast_bounds(ub, dtype),
            gate,
            *draws,
            self.eta,
            self.rate,
            self.gene_rate,
        )

    def __call__(
        self, X1: Any, X2: Any, lb: Any, ub: Any
    ) -> Union[Any, Tuple[Any, Any]]:
        """
        Args:
            X1, X2: Coordinate tensors of shape (N, D) or (N, D, K).
            lb, ub: Boundary constraint tensors.
        Returns:
            Tuple of generated offspring tensors (C1, C2) matching input shapes, or
            only C1 when `n_offspring` is 1.
        """
        xp = self.env.xp
        pop = X1.shape[0]
        lb = _align_bounds(lb, X1.shape, xp)
        ub = _align_bounds(ub, X1.shape, xp)

        if _use_fused_kernels(self.env, X1):
            return self._fused_call(X1, X2, lb, ub)

        gate_shape = (pop,) + (1,) * (X1.ndim - 1)
        gate = xp.random.random(gate_shape) < self.rate

        if self.n_offspring == 1:
            return self._single_child(X1, X2, lb, ub, gate)

        active = (
            (xp.random.random(X1.shape) < self.gene_rate)
            & (xp.abs(X1 - X2) > 1e-14)
            & (lb != ub)
        )

        y1 = xp.minimum(X1, X2)
        y2 = xp.maximum(X1, X2)
        delta = xp.maximum(y2 - y1, 1e-14)
        rand = xp.random.random(X1.shape)
        exp = 1.0 / (self.eta + 1.0)

        beta1 = 1.0 + 2.0 * (y1 - lb) / delta
        alpha1 = 2.0 - xp.power(beta1, -(self.eta + 1.0))
        betaq1 = xp.where(
            rand <= 1.0 / alpha1,
            xp.power(xp.maximum(rand * alpha1, 1e-14), exp),
            xp.power(xp.maximum(1.0 / (2.0 - rand * alpha1), 1e-14), exp),
        )
        c1 = xp.clip(0.5 * ((y1 + y2) - betaq1 * delta), lb, ub)

        beta2 = 1.0 + 2.0 * (ub - y2) / delta
        alpha2 = 2.0 - xp.power(beta2, -(self.eta + 1.0))
        betaq2 = xp.where(
            rand <= 1.0 / alpha2,
            xp.power(xp.maximum(rand * alpha2, 1e-14), exp),
            xp.power(xp.maximum(1.0 / (2.0 - rand * alpha2), 1e-14), exp),
        )
        c2 = xp.clip(0.5 * ((y1 + y2) + betaq2 * delta), lb, ub)

        swap = xp.random.random(X1.shape) <= 0.5
        final1 = xp.where(swap, c2, c1)
        final2 = xp.where(swap, c1, c2)

        C1_pos = xp.where(active, final1, X1)
        C2_pos = xp.where(active, final2, X2)

        C1 = xp.where(gate, C1_pos, X1)
        C2 = xp.where(gate, C2_pos, X2)
        return C1, C2


class OnePointCrossoverTensor:
    """
    Vectorized One-Point Crossover for batches of multidimensional coordinate tensors.
    """

    def __init__(self, env: Environment, rate: float = 1.0):
        self.env = env
        self.rate = rate

    def __call__(self, X1: Any, X2: Any, lb: Any, ub: Any) -> Tuple[Any, Any]:
        """
        Args:
            X1, X2: Coordinate tensors of shape (N, D) or (N, D, K).
            lb, ub: Boundary constraint tensors.
        Returns:
            Tuple of generated offspring tensors (C1, C2) matching input shapes.
        """
        xp = self.env.xp
        pop, n_vars = X1.shape[0], X1.shape[1]
        lb = _align_bounds(lb, X1.shape, xp)
        ub = _align_bounds(ub, X1.shape, xp)

        gate_shape = (pop,) + (1,) * (X1.ndim - 1)
        gate = xp.random.random(gate_shape) < self.rate

        if n_vars > 1:
            points = xp.random.randint(1, n_vars, size=(pop, 1))
            idx = xp.arange(n_vars)[None, :]
            mask = idx < points
            mask = mask.reshape((pop, n_vars) + (1,) * (X1.ndim - 2))
            C1_pos = xp.where(mask, X1, X2)
            C2_pos = xp.where(mask, X2, X1)
        else:
            C1_pos, C2_pos = X1, X2

        C1 = xp.clip(xp.where(gate, C1_pos, X1), lb, ub)
        C2 = xp.clip(xp.where(gate, C2_pos, X2), lb, ub)
        return C1, C2


class BitFlipMutationTensor:
    """
    High-speed binary tensor flip operations on GPU/CPU memory.
    """

    def __init__(self, env: Environment, rate: float = 0.025):
        self.env = env
        self.rate = rate

    def __call__(self, X: Any, lb: Any = None, ub: Any = None) -> Any:
        """
        Args:
            X: Matrix coordinate tensor composed of binary spaces.
            lb, ub: Unused optional bounds for layout consistency.
        Returns:
            Mutated binary tensor matching input shape.
        """
        xp = self.env.xp
        active = xp.random.random(X.shape) < self.rate
        return xp.where(active, 1 - X, X)


class PolynomialMutationTensor:
    """
    Polynomial Mutation designed for tensorized execution.
    """

    def __init__(self, env: Environment, eta: int = 20, rate: float = 1 / 30):
        """Initialization method.

        Args:
            env: Environment whose array module (numpy / cupy) runs the operator.
            eta: Distribution index (larger values yield smaller perturbations).
            rate: Probability of mutating each variable (usually 1 / n_variables).

        """

        self.env = env
        self.eta = eta
        self.rate = rate

    def __call__(self, X: Any, lb: Any, ub: Any) -> Any:
        """
        Args:
            X: Coordinate tensor of shape (N, D) or (N, D, K).
            lb, ub: Boundary constraint tensors.
        Returns:
            Mutated coordinate tensor matching input shape.
        """
        xp = self.env.xp
        lb = _align_bounds(lb, X.shape, xp)
        ub = _align_bounds(ub, X.shape, xp)

        if _use_fused_kernels(self.env, X):
            xp = xp.__wrapped__
            return _get_variation_kernel(xp, "polynomial")(
                X,
                _cast_bounds(lb, X.dtype),
                _cast_bounds(ub, X.dtype),
                xp.random.random(X.shape, X.dtype),
                xp.random.random(X.shape, X.dtype),
                self.eta,
                self.rate,
            )

        active = (xp.random.random(X.shape) < self.rate) & (lb != ub)

        delta1 = (X - lb) / xp.maximum(ub - lb, 1e-14)
        delta2 = (ub - X) / xp.maximum(ub - lb, 1e-14)
        rand = xp.random.random(X.shape)
        exp = 1.0 / (self.eta + 1.0)

        val_lo = 2.0 * rand + (1.0 - 2.0 * rand) * xp.power(
            xp.maximum(1.0 - delta1, 0.0), self.eta + 1.0
        )
        dq_lo = xp.power(xp.maximum(val_lo, 1e-14), exp) - 1.0

        val_hi = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xp.power(
            xp.maximum(1.0 - delta2, 0.0), self.eta + 1.0
        )
        dq_hi = 1.0 - xp.power(xp.maximum(val_hi, 1e-14), exp)

        deltaq = xp.where(rand <= 0.5, dq_lo, dq_hi)
        X_new = xp.clip(X + deltaq * (ub - lb), lb, ub)

        return xp.where(active, X_new, X)


# CUDA OPERATORS

# The function `select_parents`, given by each optimizer, goes between both sources
_PARENTS_SRC = r"""
// Two different integers in [0, n)
__device__ inline void distinct_pair(
    const unsigned int words[2], int n, int* first, int* second
) {
    *first = below(words[0], n);
    *second = n > 1 ? (*first + 1 + below(words[1], n - 1)) % n : *first;
}
"""

_OFFSPRING_SRC = r"""
#define GENES 4

__device__ inline REAL mutate(
    REAL x, REAL low, REAL high, REAL eta, unsigned long long rate,
    unsigned int gene, unsigned int u
) {
    return gene < rate
        ? polynomial_mutation<REAL>(x, low, high, eta, uniform<REAL>(u)) : x;
}

// Each thread creates GENES consecutive genes of the children of a pair of parents.
// The second children are stored after the first ones.
extern "C" __global__ void create_offspring(
    const REAL* __restrict__ X, REAL* __restrict__ O,
    const int* __restrict__ mating, int mating_size,
    const REAL* __restrict__ lb, const REAL* __restrict__ ub,
    const unsigned int* __restrict__ key, unsigned int generation,
    REAL sbx_eta, unsigned long long sbx_rate, unsigned long long gene_rate,
    REAL mutation_eta, unsigned long long mutation_rate,
    int n_pairs, int n_variables, int n_dimensions
) {
    const int size = n_variables * n_dimensions;
    const int n_groups = (size + GENES - 1) / GENES;
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long) n_pairs * n_groups) return;
    const int i = (int) (tid / n_groups);
    const int start = (int) (tid % n_groups) * GENES;

    // Drawn once per pair: every thread of the pair gets the same words
    unsigned int p[4] = {(unsigned int) i, 0u, generation, 1u};
    philox(p, key[0], key[1]);
    unsigned int q[4] = {(unsigned int) i, 1u, generation, 1u};
    philox(q, key[0], key[1]);
    const unsigned int words[4] = {p[0], p[1], p[3], q[0]};
    int first, second;
    select_parents(i, words, mating, mating_size, &first, &second);
    const REAL* x1 = X + (long long) first * size;
    const REAL* x2 = X + (long long) second * size;
    const bool crossover = p[2] < sbx_rate;
    REAL* children = O + (long long) i * size;

    for (int g = start; g < start + GENES && g < size; g++) {
        const int v = g / n_dimensions;
        const REAL low = lb[v], high = ub[v];
        REAL a = x1[g], b = x2[g];
        if (low != high) {
            unsigned int w[4] = {(unsigned int) i, (unsigned int) g, generation, 0u};
            philox(w, key[0], key[1]);
            const bool active = crossover && w[0] < gene_rate
                && fabs(a - b) > (REAL) 1e-14;
            const REAL u = uniform<REAL>(w[1]);
#if N_CHILDREN == 1
            if (active)
                a = sbx_child<REAL>(a, b, low, high, sbx_eta, u, w[0] < gene_rate / 2);
            a = mutate(a, low, high, mutation_eta, mutation_rate, w[2], w[3]);
#else
            if (active) {
                const REAL lowest = sbx_child<REAL>(a, b, low, high, sbx_eta, u, false);
                const REAL highest = sbx_child<REAL>(a, b, low, high, sbx_eta, u, true);
                const bool swap = w[2] >> 31;
                a = swap ? highest : lowest;
                b = swap ? lowest : highest;
            }
            unsigned int m[4] = {(unsigned int) i, (unsigned int) g, generation, 2u};
            philox(m, key[0], key[1]);
            a = mutate(a, low, high, mutation_eta, mutation_rate, m[0], m[1]);
            b = mutate(b, low, high, mutation_eta, mutation_rate, m[2], m[3]);
#endif
        }
        children[g] = a;
#if N_CHILDREN == 2
        children[(long long) n_pairs * size + g] = b;
#endif
    }
}
"""


class CudaVariation:
    """
    Mating selection, SBX and polynomial mutation in a single CUDA kernel, which also
    generates its own random numbers. It is shared by the `*Cuda` optimizers.
    """

    def __init__(
        self, space: Any, n_pairs: int, n_children: int, select_parents: str
    ) -> None:
        """Initialization method.

        Args:
            space: Tensorized space, whose backend should be `cupy`.
            n_pairs: Number of pairs of parents.
            n_children: Number of children per pair of parents (1 or 2).
            select_parents: CUDA source of the function that selects the parents:
                `void select_parents(int pair, const unsigned int words[4],
                const int* mating, int mating_size, int* first, int* second)`.
                The words are random and may be used by `distinct_pair`.

        """

        xp = space.env.xp.__wrapped__
        dtype = space.X.dtype

        self._xp = xp
        self._n_pairs = n_pairs
        self._bounds = [
            xp.ascontiguousarray(xp.asarray(bound, dtype=dtype).reshape(-1))
            for bound in (space.lb, space.ub)
        ]
        self._offspring = xp.empty(
            (n_pairs * n_children,) + space.X.shape[1:], dtype=dtype
        )

        # The key is drawn by the first call, so it depends on `cupy.random.seed`
        self._key = None
        self._generation = 0

        source = cuda.PHILOX_SRC + _VARIATION_SRC + _PARENTS_SRC
        self._kernel = cuda.get_kernel(
            xp,
            source + select_parents + _OFFSPRING_SRC,
            "create_offspring",
            (f"-DREAL={cuda.real_type(dtype)}", f"-DN_CHILDREN={n_children}"),
        )
        self._kernel.compile()

    @staticmethod
    def supports(crossover: Any, mutation: Any) -> bool:
        """Checks if the kernel implements a pair of operators."""
        return (
            type(crossover) is SBXCrossoverTensor
            and type(mutation) is PolynomialMutationTensor
        )

    def __call__(
        self,
        X: Any,
        crossover: SBXCrossoverTensor,
        mutation: PolynomialMutationTensor,
        mating: Any,
        mating_size: int = 0,
    ) -> Any:
        """
        Args:
            X: Coordinate tensor of shape (N, D, K).
            crossover: Operator that holds the parameters of the SBX.
            mutation: Operator that holds the parameters of the polynomial mutation.
            mating: Array of `int32` used by `select_parents`.
            mating_size: Integer used by `select_parents`.
        Returns:
            Offspring tensor, which is overwritten by the next call.
        """
        if self._key is None:
            self._key = cuda.random_key(self._xp)

        _, n_variables, n_dimensions = X.shape
        real = X.dtype.type

        cuda.launch(
            self._kernel,
            self._n_pairs * ((n_variables * n_dimensions + 3) // 4),
            self._xp.ascontiguousarray(X),
            self._offspring,
            mating,
            np.int32(mating_size),
            *self._bounds,
            self._key,
            np.uint32(self._generation),
            real(crossover.eta),
            cuda.probability(crossover.rate),
            cuda.probability(crossover.gene_rate),
            real(mutation.eta),
            cuda.probability(mutation.rate),
            np.int32(self._n_pairs),
            np.int32(n_variables),
            np.int32(n_dimensions),
        )
        self._generation += 1

        return self._offspring
