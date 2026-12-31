"""Differential Evolution-based algorithms.
"""

import copy
import functools
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

import opytimizer.math.distribution as d
import opytimizer.math.random as r
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer, TensorizedOptimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import _SingleObjectiveSpace, _SingleObjectiveTensorSpace
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class DE(Optimizer):
    """A DE class, inherited from Optimizer.

    This is the designed class to define DE-related
    variables and methods.

    References:
        R. Storn. On the usage of differential evolution for function optimization.
        Proceedings of North American Fuzzy Information Processing (1996).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        super(DE, self).__init__()

        self.CR = 0.9
        self.F = 0.7

        self.build(params)

        logger.info("Class overrided.")

    @property
    def CR(self) -> float:
        """Crossover probability."""

        return self._CR

    @CR.setter
    def CR(self, CR: float) -> None:
        if not isinstance(CR, (float, int)):
            raise e.TypeError("`CR` should be a float or integer")
        if CR < 0 or CR > 1:
            raise e.ValueError("`CR` should be between 0 and 1")

        self._CR = CR

    @property
    def F(self) -> float:
        """Differential weight."""

        return self._F

    @F.setter
    def F(self, F: float) -> None:
        if not isinstance(F, (float, int)):
            raise e.TypeError("`F` should be a float or integer")
        if F < 0 or F > 2:
            raise e.ValueError("`F` should be between 0 and 2")

        self._F = F

    def _mutate_agent(
        self, agent: Agent, alpha: Agent, beta: Agent, gamma: Agent
    ) -> Agent:
        """Mutates a new agent based on pre-picked distinct agents (eq. 4).

        Args:
            agent: Current agent.
            alpha: 1st picked agent.
            beta: 2nd picked agent.
            gamma: 3rd picked agent.

        Returns:
            (Agent): A mutated agent.

        """

        # Only the position changes, so the other attributes are shared
        a = copy.copy(agent)
        a.position = agent.position.copy()

        R = r.generate_integer_random_number(0, agent.n_variables)

        r1 = r.generate_uniform_random_number(size=a.n_variables)

        mask = r1 < self.CR
        mask[R] = True
        a.position[mask] = alpha.position[mask] + self.F * (
            beta.position[mask] - gamma.position[mask]
        )

        return a

    def update(self, space: _SingleObjectiveSpace, function: Function) -> None:
        """Wraps Differential Evolution over all agents and variables (eq. 1-4).

        Args:
            space: Space containing agents and update-related information.
            function: A Function object that will be used as the objective function.

        """

        n_agents = len(space.agents)

        for i, agent in enumerate(space.agents):
            # Picks among the other agents, by skipping the index of the current one
            C = d.generate_choice_distribution(n_agents - 1, size=3)
            C[C >= i] += 1

            a = self._mutate_agent(
                agent, space.agents[C[0]], space.agents[C[1]], space.agents[C[2]]
            )
            a.clip_by_bound()

            a.fit = function(a.position)
            if a.fit < agent.fit:
                agent.position = a.position
                agent.fit = a.fit

        self._mark_evaluated(space, function)


class DETensor(DE, TensorizedOptimizer):
    """A DETensor class, inherited from DE.

    Fully tensorized DE/rand/1/bin, which runs on both NumPy and CuPy.

    The whole population is replaced at once: every trial of a generation is
    created from the population of the previous one. `update` writes the trials
    to `space.X`, and `evaluate` evaluates them and keeps the better of each
    agent and its trial.

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        super().__init__(params)

        self.global_best_position = None
        self.global_best_fit = None

        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy
        self._dtype = None
        self._trials = None  # buffer that receives the trials
        self._population = None  # current agents, while `space.X` holds the trials

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        if space.n_agents < 4:
            raise e.ValueError("`n_agents` should be >= 4")

        self._xp = space.env.xp.__wrapped__
        self._dtype = np.dtype(space.env.dtype)
        self._trials = self._xp.empty_like(space.X)
        self._population = None

    def _pick_parents(self, n_agents: int) -> Tuple[Any, Any, Any]:
        """Picks three distinct agents, other than the current one, for every agent.

        Args:
            n_agents: Number of agents.

        Returns:
            (Tuple[Any, Any, Any]): Indexes of the parents, of shape (n_agents,) each.

        """

        xp = self._xp
        r1, r2, r3 = xp.random.random((3, n_agents))

        # Each parent skips the agents that are already taken, from the lowest
        # to the highest index
        agent = xp.arange(n_agents)
        alpha = (r1 * (n_agents - 1)).astype(agent.dtype)
        alpha += alpha >= agent

        low, high = xp.minimum(agent, alpha), xp.maximum(agent, alpha)
        beta = (r2 * (n_agents - 2)).astype(agent.dtype)
        beta += beta >= low
        beta += beta >= high

        gamma = (r3 * (n_agents - 3)).astype(agent.dtype)
        gamma += gamma >= xp.minimum(low, beta)
        gamma += gamma >= xp.maximum(low, xp.minimum(high, beta))
        gamma += gamma >= xp.maximum(high, beta)

        return alpha, beta, gamma

    def _create_trials(self, space: _SingleObjectiveTensorSpace) -> None:
        """Writes the trials of the whole population to `_trials` (eq. 4).

        Args:
            space: Space containing the population.

        """

        xp = self._xp
        X = space.X
        n_agents, n_variables = X.shape[:2]

        alpha, beta, gamma = self._pick_parents(n_agents)

        # As in `DE`, all the dimensions of a variable are crossed over together
        if xp.__name__ == "cupy":
            # Drawn in the dtype of the population, which is faster in float32
            r1 = xp.random.random((n_agents, n_variables), dtype=self._dtype)
        else:
            r1 = xp.random.random((n_agents, n_variables))
        mask = r1 < self.CR
        R = xp.floor(xp.random.random((n_agents, 1)) * n_variables)
        mask |= xp.arange(n_variables) == R

        trials = self._trials
        xp.subtract(xp.take(X, beta, axis=0), xp.take(X, gamma, axis=0), out=trials)
        trials *= self._dtype.type(self.F)
        trials += xp.take(X, alpha, axis=0)
        xp.copyto(trials, X, where=~mask[:, :, None])

    def _select(
        self, space: _SingleObjectiveTensorSpace, trials: Any, fit: Any
    ) -> None:
        """Replaces the agents that are worse than their trials.

        Args:
            space: Space containing the population.
            trials: Positions of the trials.
            fit: Fitness of the trials.

        """

        xp = self._xp
        improved = fit < space.F

        xp.copyto(space.X, trials, where=improved[:, None, None])
        space.F = xp.where(improved, fit, space.F)

    def _compute_fit(self, X: Any, function: Function) -> Any:
        """Evaluates a whole population.

        Args:
            X: Positions of shape (n_agents, n_variables, n_dimensions).
            function: A Function object that will be used as the objective function.

        Returns:
            (Any): Fitness of shape (n_agents,).

        """

        fit = function(X, self._xp)

        if fit.shape != X.shape[:1]:
            raise e.SizeError(
                f"`function` should return an array of shape {X.shape[:1]}, "
                f"but returned {fit.shape}. The population has shape {X.shape}, "
                "so its reductions should use `axis=(1, 2)`"
            )

        return fit

    def _find_best(self, space: _SingleObjectiveTensorSpace) -> Tuple[Any, Any]:
        """Copies the best agent of the population.

        Args:
            space: Space containing the population.

        Returns:
            (Tuple[Any, Any]): Position and fitness of the best agent.

        """

        xp = self._xp
        best = xp.argmin(space.F)

        return xp.take(space.X, best, axis=0), xp.take(space.F, best)

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the initial population or the trials created by `update`,
        which replace the agents that they improve.

        Args:
            space: Space containing the population.
            function: A Function object that will be used as the objective function.

        """

        xp = self._xp

        if self._population is None:
            fit = xp.array(self._compute_fit(space.X, function), dtype=self._dtype)
            # An invalid agent is the worst one, so any valid trial replaces it
            space.F = xp.where(xp.isnan(fit), xp.inf, fit).astype(self._dtype)
        else:
            # The population is back before the call, which raises an exception
            # when the budget is exhausted
            trials, space.X = space.X, self._population
            self._population = None

            fit = self._compute_fit(trials, function)
            fit = xp.ascontiguousarray(fit, dtype=self._dtype)
            self._select(space, trials, fit)

        # An agent is only replaced by a better one, so the best agent of the
        # population is the best solution found so far
        self.global_best_position, self.global_best_fit = self._find_best(space)

        space.best_agent.position = self.global_best_position
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveTensorSpace) -> None:
        """Wraps Differential Evolution over the whole population (eq. 1-4).

        Args:
            space: Space containing the population.

        """

        self._create_trials(space)
        self._population, space.X = space.X, self._trials


_DE_KERNELS_SRC = r"""
// Philox4x32-10 (Salmon et al., 2011): 4 random words for every counter and key
__device__ inline void philox(unsigned int c[4], unsigned int k0, unsigned int k1) {
    for (int i = 0; i < 10; i++) {
        const unsigned int hi0 = __umulhi(0xD2511F53u, c[0]);
        const unsigned int lo0 = 0xD2511F53u * c[0];
        const unsigned int hi1 = __umulhi(0xCD9E8D57u, c[2]);
        const unsigned int lo1 = 0xCD9E8D57u * c[2];
        c[0] = hi1 ^ c[1] ^ k0;
        c[1] = lo1;
        c[2] = hi0 ^ c[3] ^ k1;
        c[3] = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

// Each thread creates up to 4 variables of a trial, one for each random word
extern "C" __global__
void create_trials(
    const REAL* __restrict__ x,
    REAL* __restrict__ trials,
    const unsigned int* __restrict__ key,
    const unsigned int generation,
    const REAL F,
    const unsigned long long CR,  // crossover probability, scaled by 2^32
    const int n_agents,
    const int n_variables,
    const int n_dimensions
) {
    const int n_chunks = (n_variables + 3) / 4;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int) n_agents * n_chunks) return;

    const int agent = idx / n_chunks;
    const int chunk = idx % n_chunks;

    // The threads of an agent draw the same parents and the same variable R
    unsigned int w[4] = {(unsigned int) agent, 0u, generation, 0u};
    philox(w, key[0], key[1]);

    // Distinct parents: each one skips the agents that are already taken
    int a = __umulhi(w[0], n_agents - 1);
    a += a >= agent;
    const int lo = min(agent, a), hi = max(agent, a);
    int b = __umulhi(w[1], n_agents - 2);
    b += b >= lo;
    b += b >= hi;
    int c = __umulhi(w[2], n_agents - 3);
    c += c >= min(lo, b);
    c += c >= max(lo, min(hi, b));
    c += c >= max(hi, b);
    const int R = __umulhi(w[3], n_variables);

    unsigned int r[4] = {(unsigned int) agent, (unsigned int) chunk, generation, 1u};
    philox(r, key[0], key[1]);

    const size_t row = (size_t) n_variables * n_dimensions;
    const REAL* target = x + agent * row;
    const REAL* alpha = x + a * row;
    const REAL* beta = x + b * row;
    const REAL* gamma = x + c * row;
    REAL* trial = trials + agent * row;

    for (int i = 0; i < 4; i++) {
        const int variable = 4 * chunk + i;
        if (variable >= n_variables) return;

        const bool crossed = r[i] < CR || variable == R;
        for (int d = 0; d < n_dimensions; d++) {
            const size_t j = (size_t) variable * n_dimensions + d;
            trial[j] = crossed ? alpha[j] + F * (beta[j] - gamma[j]) : target[j];
        }
    }
}

extern "C" __global__
void select_trials(
    REAL* __restrict__ x,
    const REAL* __restrict__ trials,
    const REAL* __restrict__ fit,
    const REAL* __restrict__ trials_fit,
    REAL* __restrict__ new_fit,
    const int n_agents,
    const int n_features
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n_agents * n_features) return;

    const int agent = idx / n_features;
    const bool improved = trials_fit[agent] < fit[agent];

    if (improved) x[idx] = trials[idx];
    if (idx % n_features == 0) new_fit[agent] = improved ? trials_fit[agent] : fit[agent];
}

extern "C" __global__
void copy_best(
    const REAL* __restrict__ x,
    const REAL* __restrict__ fit,
    const long long* __restrict__ best,
    REAL* __restrict__ best_position,
    REAL* __restrict__ best_fit,
    const int n_features
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    best_position[idx] = x[(size_t) best[0] * n_features + idx];
    if (idx == 0) best_fit[0] = fit[best[0]];
}
"""

_BLOCK_SIZE = 256


@functools.lru_cache(maxsize=None)
def _get_de_kernel(xp: Any, name: str, real: str) -> Any:
    """Returns (and memoizes, per array module) a CUDA kernel of `DECuda`."""

    return xp.RawKernel(_DE_KERNELS_SRC, name, options=(f"-DREAL={real}",))


class DECuda(DETensor):
    """A DECuda class, inherited from DETensor.

    DE/rand/1/bin with CuPy RawKernels. The parents, the crossover and the mutation
    run in a single kernel, which also generates its own random numbers, so no
    random array is stored or read. The replacement runs in a second one.

    References:
        J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
        Parallel random numbers: As easy as 1, 2, 3.
        International Conference for High Performance Computing (2011).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        super().__init__(params)

        self._real = None  # C type of the population
        self._key = None  # key of the random numbers, stored on the device
        self._generation = 0

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        if not space.env.use_cuda:
            raise e.ValueError("`DECuda` requires a space with the `cupy` backend")

        super().compile(space)

        if self._dtype not in (np.float32, np.float64):
            raise e.TypeError("`dtype` should be `float32` or `float64`")
        self._real = "float" if self._dtype == np.float32 else "double"

        # Builds the kernels
        self._key = self._xp.zeros(2, dtype=np.uint32)
        self._create_trials(space)
        self._select(space, space.X, space.F)
        self._find_best(space)
        self._key = None

    def _run(self, name: str, n_threads: int, *args) -> None:
        """Launches a kernel.

        Args:
            name: Name of the kernel.
            n_threads: Number of threads that have work to do.
            args: Arguments of the kernel.

        """

        n_blocks = (n_threads + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        kernel = _get_de_kernel(self._xp, name, self._real)
        kernel((n_blocks,), (_BLOCK_SIZE,), args)

    def _create_trials(self, space: _SingleObjectiveTensorSpace) -> None:
        """Writes the trials of the whole population to `_trials` (eq. 4).

        Args:
            space: Space containing the population.

        """

        n_agents, n_variables, n_dimensions = space.X.shape

        if self._key is None:
            self._key = self._xp.random.randint(0, 2**32, size=2, dtype=np.uint32)
            self._generation = 0

        self._run(
            "create_trials",
            n_agents * ((n_variables + 3) // 4),
            self._xp.ascontiguousarray(space.X),
            self._trials,
            self._key,
            np.uint32(self._generation),
            self._dtype.type(self.F),
            np.uint64(round(self.CR * 2**32)),
            np.int32(n_agents),
            np.int32(n_variables),
            np.int32(n_dimensions),
        )
        self._generation += 1

    def _select(
        self, space: _SingleObjectiveTensorSpace, trials: Any, fit: Any
    ) -> None:
        """Replaces the agents that are worse than their trials.

        Args:
            space: Space containing the population.
            trials: Positions of the trials.
            fit: Fitness of the trials.

        """

        n_agents = space.X.shape[0]
        new_fit = self._xp.empty_like(space.F)

        self._run(
            "select_trials",
            space.X.size,
            space.X,
            self._xp.ascontiguousarray(trials),
            space.F,
            fit,
            new_fit,
            np.int32(n_agents),
            np.int32(space.X.size // n_agents),
        )
        space.F = new_fit

    def _find_best(self, space: _SingleObjectiveTensorSpace) -> Tuple[Any, Any]:
        """Copies the best agent of the population.

        Args:
            space: Space containing the population.

        Returns:
            (Tuple[Any, Any]): Position and fitness of the best agent.

        """

        xp = self._xp
        position = xp.empty(space.X.shape[1:], dtype=self._dtype)
        fit = xp.empty((), dtype=self._dtype)

        self._run(
            "copy_best",
            position.size,
            space.X,
            space.F,
            xp.argmin(space.F),
            position,
            fit,
            np.int32(position.size),
        )

        return position, fit

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the initial population or the trials created by `update`,
        which replace the agents that they improve.

        Args:
            space: Space containing the population.
            function: A Function object that will be used as the objective function.

        """

        if self._population is None:
            # A new run draws a new key, so it depends on the seed of `cupy.random`
            self._key = None

        super().evaluate(space, function)
