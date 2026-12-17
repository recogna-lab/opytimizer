"""EACOP: Evolutionary Algorithm for COmplex-process oPtimization (bEACOP and iEACOP).

References:
    A. Tangherloni, V. Coelho, F. M. Buffa, and P. Cazzaniga, "A modified EACOP
    implementation for real-parameter single objective optimization problems,"
    2024 IEEE Congress on Evolutionary Computation (CEC), 2024.

    J. A. Egea, D. Henriques, T. Cokelaer, A. F. Villaverde, A. MacNamara,
    D.-P. Danciu, J. R. Banga, and J. Saez-Rodriguez, "MEIGO: an open-source
    software suite based on metaheuristics for global optimization in systems
    biology and bioinformatics," BMC Bioinformatics, vol. 15, art. 136, 2014.

"""

import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import distance
from scipy.stats import qmc

import opytimizer.utils.exception as e
from opytimizer.core import Function, Optimizer, TensorizedOptimizer
from opytimizer.core.optimizer import _to_host
from opytimizer.core.space import _SingleObjectiveSpace, _SingleObjectiveTensorSpace
from opytimizer.utils import logging

logger = logging.get_logger(__name__)

# Local optimizers that receive the search bounds in the reference code
_BOUNDED_METHODS = ("L-BFGS-B", "Powell")

_CREATION_METHODS = ("uniform", "logarithmic", "latin")


def population_size(n_variables: int) -> int:
    """Population size suggested by the reference code (its `heuristic`).

    It is the smallest even integer n with n (n - 1) >= 10 D, i.e., the number of
    pairwise combinations per iteration is about 10 times the problem size.

    Args:
        n_variables: Number of decision variables D.

    Returns:
        (int): Suggested number of agents.

    """

    d = 10 * n_variables
    n = int(math.ceil((1 + math.sqrt(1 + 4 * d)) / 2.0))

    return n if n % 2 == 0 else n + 1


class _EACOP(Optimizer):
    """Base class with the operators shared by bEACOP and iEACOP."""

    # Whether the second bound of the combination / go-beyond hyper-rectangle is
    # clipped (the reference bEACOP code tests the already clipped first bound
    # instead, so it never clips the second one). That bound lies between the two
    # parents, so this only matters when a parent is out of bounds, which can
    # follow a local search with an unbounded method
    _clip_second_bound = True

    # Array module of the population (numpy here, numpy / cupy in the tensors)
    _xp = np

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        n_change: int = 20,
        epsilon: float = 1e-3,
        balance: float = 0.5,
        n1: int = 1,
        n2: int = 10,
        coeff: int = 0,
        optimization_method: Optional[str] = None,
        creation_method: str = "uniform",
        seed: Optional[int] = None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            n_change: Iterations without improvement before an individual is
                re-initialized (and the iEACOP local-search restart period).
            epsilon: Relative-difference threshold below which two individuals are
                considered duplicates.
            balance: Weight of diversity against quality when choosing the
                starting point of the second local search.
            n1: Fitness evaluations required before the first local search.
            n2: Fitness evaluations (and, in iEACOP, iterations) between local
                searches from offspring.
            coeff: Number of initial candidates M; 0 means 10 D.
            optimization_method: `scipy.optimize.minimize` method of the local
                search (Powell and L-BFGS-B receive the bounds).
            creation_method: How random solutions are created: "uniform",
                "logarithmic" or "latin".
            seed: Base seed of the Latin hypercube sampler (only for "latin").

        """

        super().__init__()

        self.n_change = n_change
        self.epsilon = epsilon
        self.balance = balance
        self.n1 = n1
        self.n2 = n2
        self.coeff = coeff
        self.optimization_method = optimization_method
        self.creation_method = creation_method
        self.seed = seed

        self.build(params)

    @property
    def n_change(self) -> int:
        """Iterations without improvement before re-initialization."""
        return self._n_change

    @n_change.setter
    def n_change(self, n_change: int) -> None:
        if not isinstance(n_change, int):
            raise e.TypeError("`n_change` should be an integer")
        if n_change <= 0:
            raise e.ValueError("`n_change` should be > 0")
        self._n_change = n_change

    @property
    def epsilon(self) -> float:
        """Duplicate-detection threshold."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, epsilon: float) -> None:
        if not isinstance(epsilon, (float, int)):
            raise e.TypeError("`epsilon` should be a float or integer")
        if epsilon < 0:
            raise e.ValueError("`epsilon` should be >= 0")
        self._epsilon = epsilon

    @property
    def balance(self) -> float:
        """Weight of diversity in the choice of the local-search start."""
        return self._balance

    @balance.setter
    def balance(self, balance: float) -> None:
        if not isinstance(balance, (float, int)):
            raise e.TypeError("`balance` should be a float or integer")
        if not 0 <= balance <= 1:
            raise e.ValueError("`balance` should be between 0 and 1")
        self._balance = balance

    @property
    def n1(self) -> int:
        """Evaluations required before the first local search."""
        return self._n1

    @n1.setter
    def n1(self, n1: int) -> None:
        if not isinstance(n1, int):
            raise e.TypeError("`n1` should be an integer")
        if n1 < 0:
            raise e.ValueError("`n1` should be >= 0")
        self._n1 = n1

    @property
    def n2(self) -> int:
        """Evaluations (and iEACOP iterations) between offspring local searches."""
        return self._n2

    @n2.setter
    def n2(self, n2: int) -> None:
        if not isinstance(n2, int):
            raise e.TypeError("`n2` should be an integer")
        if n2 <= 0:
            raise e.ValueError("`n2` should be > 0")
        self._n2 = n2

    @property
    def coeff(self) -> int:
        """Number of initial candidates (0 means 10 D)."""
        return self._coeff

    @coeff.setter
    def coeff(self, coeff: int) -> None:
        if not isinstance(coeff, int):
            raise e.TypeError("`coeff` should be an integer")
        if coeff < 0:
            raise e.ValueError("`coeff` should be >= 0")
        self._coeff = coeff

    @property
    def optimization_method(self) -> Optional[str]:
        """Method of the local search."""
        return self._optimization_method

    @optimization_method.setter
    def optimization_method(self, optimization_method: Optional[str]) -> None:
        if optimization_method is not None and not isinstance(optimization_method, str):
            raise e.TypeError("`optimization_method` should be a string or None")
        self._optimization_method = optimization_method

    @property
    def creation_method(self) -> str:
        """How random solutions are created."""
        return self._creation_method

    @creation_method.setter
    def creation_method(self, creation_method: str) -> None:
        if creation_method not in _CREATION_METHODS:
            raise e.ValueError(
                f"`creation_method` should be one of {_CREATION_METHODS}"
            )
        self._creation_method = creation_method

    @property
    def seed(self) -> Optional[int]:
        """Base seed of the Latin hypercube sampler."""
        return self._seed

    @seed.setter
    def seed(self, seed: Optional[int]) -> None:
        if seed is not None and not isinstance(seed, int):
            raise e.TypeError("`seed` should be an integer or None")
        self._seed = seed

    @classmethod
    def population_size(cls, n_variables: int) -> int:
        """Population size suggested by the reference code (see `population_size`)."""
        return population_size(n_variables)

    def compile(self, space: _SingleObjectiveSpace) -> None:
        """Compiles the bounds and resets the state of the search.

        Args:
            space: A SingleObjectiveSpace object.

        """

        self._shape = (space.n_variables, space.n_dimensions)
        self._dim = space.n_variables * space.n_dimensions

        # Positions are handled as flat vectors, one bound per flat entry
        lb = np.repeat(_to_host(space.lb).astype(float).reshape(-1), space.n_dimensions)
        ub = np.repeat(_to_host(space.ub).astype(float).reshape(-1), space.n_dimensions)
        self._lb, self._ub = lb, ub
        self._bounds = tuple([float(lo), float(hi)] for lo, hi in zip(lb, ub))

        n, m = space.n_agents, self.coeff or 10 * self._dim
        if n < 3:
            raise e.ValueError(f"{self.algorithm} requires at least 3 agents")
        if m < n:
            raise e.ValueError(
                "`coeff` (or 10 * n_variables) should be >= the number of agents"
            )
        if self.creation_method == "logarithmic" and np.any((lb == 0) | (ub <= 0)):
            raise e.ValueError(
                "The logarithmic creation method requires lb != 0 and ub > 0"
            )

        self._initialized = False
        self._iterations = 0
        self._local_fit_evals = 0
        self._last_best_local = 0
        self._last_restart_local = 0
        self._local_solutions: List[Tuple[np.ndarray, float]] = []
        self._opt_method = self.optimization_method or "Powell"

        self._compile_variant()

    def _compile_variant(self) -> None:
        """Sets the state that differs between bEACOP and iEACOP."""
        raise NotImplementedError

    # ------------------------------------------------------------------ backend

    def _rand(self, shape):
        """Uniform draws in [0, 1), consumed in the reference order."""
        return np.random.random(shape)

    def _randint(self, low: int, high: int) -> int:
        """Integer in [low, high], like `random.randint`."""
        return int(np.random.randint(low, high + 1))

    def _clip(self, values):
        return np.clip(values, self._lb, self._ub)

    def _as_backend(self, x):
        """Converts a (host) solution to the array type of the population."""
        return np.asarray(x, dtype=float)

    def _objective(self, function: Function):
        """Scalar objective of a flat host vector, for `scipy.optimize.minimize`."""

        def objective(x):
            return float(np.asarray(function(x.reshape(self._shape))).reshape(-1)[0])

        return objective

    def _fitness(self, function: Function, x: np.ndarray) -> float:
        """Evaluates one flat solution (the reference `evaluate_individual`)."""
        self._local_fit_evals += 1
        return float(np.asarray(function(x.reshape(self._shape))).reshape(-1)[0])

    def _fitness_batch(self, function: Function, X: np.ndarray) -> np.ndarray:
        """Evaluates the rows of `X` one by one, in order."""
        return np.array([self._fitness(function, x) for x in X])

    # --------------------------------------------------------------- operators

    def _generate(self, k: int) -> np.ndarray:
        """Creates `k` random solutions (the reference `generate`)."""
        lb, ub = self._lb, self._ub

        if self.creation_method == "uniform":
            return lb + (ub - lb) * self._rand((k, self._dim))

        if self.creation_method == "logarithmic":
            # The number of draws per entry depends on the sign of its bound
            X = np.empty((k, self._dim))
            for m in range(k):
                for i in range(self._dim):
                    if lb[i] < 0:
                        low, high = -5.0, math.log(ub[i])
                        value = math.exp(low + (high - low) * float(self._rand(())))
                        if float(self._rand(())) > 0.5:
                            value *= -1
                    else:
                        low, high = math.log(lb[i]), math.log(ub[i])
                        value = math.exp(low + (high - low) * float(self._rand(())))
                    X[m, i] = value
            return X

        base = self.seed if self.seed is not None else 0
        sampler = qmc.LatinHypercube(d=self._dim, seed=base + self._randint(1, 100))

        return qmc.scale(sampler.random(n=k), lb, ub)

    def _sort(self) -> None:
        """Sorts the population by fitness (stable, like `list.sort`)."""
        order = self._xp.argsort(self._f, kind="stable")
        self._X, self._f, self._stuck = (
            self._X[order],
            self._f[order],
            self._stuck[order],
        )

    def _set_best(self, x, f, stuck) -> None:
        self._best_x = self._xp.array(self._as_backend(x), copy=True)
        self._best_f, self._best_stuck = float(f), int(stuck)

    def _create_individuals(self, space, function: Function) -> None:
        """Creates M candidates and keeps the N/2 best plus N/2 random others."""
        n_ind, m = space.n_agents, self.coeff or 10 * self._dim

        P = self._generate(m)
        F = self._fitness_batch(function, P)
        order = np.argsort(F, kind="stable")
        P, F = P[order], F[order]

        # Python's round (half to even), as in the reference code
        n = int(round(n_ind / 2.0))
        idx = list(range(n)) + [self._randint(n, m - 1) for _ in range(n_ind - n)]

        self._X, self._f = np.array(P[idx], copy=True), np.array(F[idx], copy=True)
        self._stuck = np.zeros(n_ind, dtype=int)
        self._sort()

        self._set_best(self._X[0], self._f[0], self._stuck[0])
        self._initialized = True

    def _check_diversity(self, function: Function) -> None:
        """Replaces individuals too similar to a better-ranked one."""
        n = len(self._f)
        for i in range(n - 1):
            xi = self._X[i]
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.abs((xi - self._X[i + 1 :]) / self._X[i + 1 :])
                # NaN (0 / 0) propagates and never counts as a duplicate
                close = np.max(values, axis=1) < self.epsilon

            for j in np.flatnonzero(close) + i + 1:
                x_new = self._generate(1)[0]
                self._X[j], self._f[j], self._stuck[j] = (
                    x_new,
                    self._fitness(function, x_new),
                    0,
                )

    def _pairs(self, n: int):
        """Indices j != i of each row i, with the bias alpha * beta of each pair."""
        I = np.repeat(np.arange(n)[:, None], n - 1, axis=1)
        J = np.array([[j for j in range(n) if j != i] for i in range(n)])
        alpha = np.where(I < J, 1, -1)
        beta = (np.abs(J - I) - 1) / float(n - 2)

        return J, alpha * beta

    def _combine(self, X, R):
        """Child of every pair (i, j) inside the biased hyper-rectangle around x_i."""
        n = X.shape[0]
        J, ab = self._pairs(n)

        Xi = X[:, None, :]
        delta = (X[J] - Xi) / 2.0
        c1 = self._clip(Xi - delta * (1 + ab)[..., None])
        c2 = Xi + delta * (1 - ab)[..., None]
        if self._clip_second_bound:
            c2 = self._clip(c2)

        return self._clip(c1 + (c2 - c1) * R)

    def _combination_method(self, function: Function) -> None:
        """Creates and evaluates the n (n - 1) offspring, sorted per parent."""
        xp, n = self._xp, len(self._f)
        R = self._rand((n, n - 1, self._dim))
        off_X = self._combine(self._X, R)
        off_f = self._fitness_batch(function, off_X.reshape(-1, self._dim)).reshape(
            n, n - 1
        )

        order = xp.argsort(off_f, axis=1, kind="stable")
        self._off_X = xp.take_along_axis(off_X, order[..., None], axis=1)
        self._off_f = xp.take_along_axis(off_f, order, axis=1)

    def _beyond_step(self, x_pr, x_ch, lambd, R):
        """New solution beyond the child, in the direction parent -> child."""
        c1 = self._clip(x_ch - (x_pr - x_ch) / lambd)
        c2 = self._clip(x_ch) if self._clip_second_bound else x_ch

        return self._clip(c1 + (c2 - c1) * R)

    def _go_beyond(self, i: int, function: Function):
        """Follows the parent -> child direction while it keeps improving."""
        x_pr, f_pr = self._X[i].copy(), self._f[i]
        x_ch, f_ch = self._off_X[i, 0].copy(), self._off_f[i, 0]

        improvement, lambd = 1, 1.0
        while f_ch < f_pr:
            x_new = self._beyond_step(x_pr, x_ch, lambd, self._rand(self._dim))
            f_new = self._fitness(function, x_new)

            x_pr, f_pr, x_ch, f_ch = x_ch, f_ch, x_new, f_new

            # The hyper-rectangle doubles every two consecutive improvements
            improvement += 1
            if improvement == 2:
                lambd /= 2.0
                improvement = 0

        return x_pr, f_pr

    def _update_population(self, function: Function) -> None:
        """(1+1) replacement with go-beyond, re-initializing stuck individuals."""
        for i in range(len(self._f)):
            if self._off_f[i, 0] < self._f[i]:
                self._X[i], self._f[i] = self._go_beyond(i, function)
                self._stuck[i] = 0
            else:
                self._stuck[i] += 1
                if self._stuck[i] > self.n_change:
                    x_new = self._generate(1)[0]
                    self._X[i], self._f[i], self._stuck[i] = (
                        x_new,
                        self._fitness(function, x_new),
                        0,
                    )

        self._sort()
        self._after_population()

    def _after_population(self) -> None:
        """Updates the best solution and the local-search state."""
        raise NotImplementedError

    def _local_search(self, x0: np.ndarray, function: Function):
        """Runs `scipy.optimize.minimize` from `x0` (evaluations are counted by `Function`)."""

        objective = self._objective(function)
        x0 = np.asarray(_to_host(x0), dtype=float)

        if self._opt_method in _BOUNDED_METHODS:
            res = minimize(objective, x0, method=self._opt_method, bounds=self._bounds)
        else:
            res = minimize(objective, x0, method=self._opt_method)

        return np.asarray(res.x, dtype=float), float(res.fun)

    def _add_local_solution(self, x: np.ndarray, f: float) -> None:
        """Stores a local-search result unless the same point is already stored."""
        if not any(np.array_equal(x, old) for old, _ in self._local_solutions):
            self._local_solutions.append((x, f))

    def _offspring_start(self):
        """Offspring balancing quality and distance to the stored local solutions."""
        Y = _to_host(self._off_X).reshape(-1, self._dim)
        FY = _to_host(self._off_f).reshape(-1)

        d = np.array(
            [
                min(distance.euclidean(y, old) for old, _ in self._local_solutions)
                for y in Y
            ]
        )

        # Ranks of the stable orderings by quality (ascending) and distance (descending)
        rank_q = np.empty(len(FY), dtype=int)
        rank_q[np.argsort(FY, kind="stable")] = np.arange(len(FY))
        rank_d = np.empty(len(d), dtype=int)
        rank_d[np.argsort(-d, kind="stable")] = np.arange(len(d))

        idx = int(np.argmin((1 - self.balance) * rank_q + self.balance * rank_d))

        return Y[idx].copy(), float(FY[idx])

    def _iterate(self, function: Function) -> None:
        """One iteration of the reference algorithm."""
        raise NotImplementedError

    # ------------------------------------------------------------- opytimizer

    def _write_back(self, space) -> None:
        """Copies the population (sorted) and the best solution to the space."""
        for agent, x, f in zip(space.agents, self._X, self._f):
            agent.position = x.reshape(self._shape).copy()
            agent.fit = f

        space.best_agent.position = self._best_x.reshape(self._shape).copy()
        space.best_agent.fit = self._best_f
        space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveSpace, function: Function) -> None:
        """Creates the population on the first call and iterates afterwards.

        Args:
            space: A SingleObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        if not self._initialized:
            self._create_individuals(space, function)
        else:
            self._iterate(function)

        self._write_back(space)

    def evaluate(self, space: _SingleObjectiveSpace, function: Function) -> None:
        """Synchronizes the space (all evaluations happen inside `update`).

        Args:
            space: A SingleObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        if self._initialized:
            self._write_back(space)


class BEACOP(_EACOP):
    """bEACOP: base EACOP, as in the reference `bEACOP.py`.

    Local searches start from the best solution whenever it changed and, otherwise,
    from offspring chosen by quality and diversity. The default local search
    method is Powell. As in the reference code, the second bound of each
    hyper-rectangle is not clipped (relevant only for parents out of bounds).

    """

    _clip_second_bound = False

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            **kwargs: Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...).

        """

        logger.info("Overriding class: Optimizer -> bEACOP.")

        super().__init__(params, **kwargs)

        logger.info("Class overrided.")

    def _compile_variant(self) -> None:
        self._apply_local_search = True

    def _after_population(self) -> None:
        if self._f[0] < self._best_f:
            self._set_best(self._X[0], self._f[0], self._stuck[0])
            self._last_best_local = 0

    def _check_local_search(self, x, f, stuck) -> bool:
        if f < self._best_f:
            self._last_best_local = 0
            self._set_best(x, f, stuck)
            return True

        self._last_best_local += 1
        return False

    def _evaluate_local_search(self, x, f, stuck) -> None:
        self._check_local_search(x, f, stuck)
        self._add_local_solution(x, f)

    def _local1(self, function: Function) -> None:
        x, f = self._local_search(self._best_x.copy(), function)
        self._evaluate_local_search(x, f, self._best_stuck)

    def _local2(self, function: Function) -> None:
        x0, _ = self._offspring_start()
        x, f = self._local_search(x0, function)
        self._evaluate_local_search(x, f, 0)

    def _iterate(self, function: Function) -> None:
        self._check_diversity(function)
        self._combination_method(function)
        self._update_population(function)

        if self._apply_local_search:
            if self._last_best_local == 0:
                self._local1(function)

            elif len(self._local_solutions) == 0:
                if self._local_fit_evals >= self.n1:
                    self._local1(function)

            # As in the reference code, the counter is never reset
            elif self._local_fit_evals >= self.n2:
                self._local2(function)

        self._iterations += 1


class IEACOP(_EACOP):
    """iEACOP: improved EACOP, as in the reference `iEACOP.py`.

    Compared with bEACOP, it clips both bounds of each hyper-rectangle, inserts the
    local-search optima into the population, switches between Powell and L-BFGS-B
    when a local search fails (if `optimization_method` is None), and deactivates
    the local search for n_change to 2 n_change iterations after a failure.

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            **kwargs: Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...).

        """

        logger.info("Overriding class: Optimizer -> iEACOP.")

        super().__init__(params, **kwargs)

        logger.info("Class overrided.")

    def _compile_variant(self) -> None:
        self._apply_local_search = False
        # Powell <-> L-BFGS-B switching is only allowed with the default method
        self._changeable = self.optimization_method is None

    def _after_population(self) -> None:
        if self._f[0] < self._best_f:
            self._set_best(self._X[0], self._f[0], self._stuck[0])
            self._last_best_local = 0
            self._last_restart_local = 0

            if self._iterations >= self.n_change * 2:
                self._apply_local_search = True
        else:
            self._last_restart_local += 1

    def _check_local_search(self, x, f, stuck) -> bool:
        if f < self._best_f:
            self._last_best_local = 0
            self._last_restart_local = 0
            self._apply_local_search = True

            # The local optimum replaces the worst individual, carrying the
            # stagnation counter of its starting point (as the reference deep copy)
            self._X[-1], self._f[-1], self._stuck[-1] = self._as_backend(x), f, stuck
            self._sort()
            self._set_best(self._X[0], self._f[0], self._stuck[0])
            return True

        self._last_best_local += 1
        self._last_restart_local += 1
        self._apply_local_search = False
        return False

    def _evaluate_local_search(self, x, f, x0, stuck, function: Function) -> None:
        if self._check_local_search(x, f, stuck):
            self._add_local_solution(x, f)
            return

        old_method = self._opt_method
        if self._changeable:
            self._opt_method = "L-BFGS-B" if old_method == "Powell" else "Powell"

            # Same starting point, other local optimizer
            x_new, f_new = self._local_search(x0, function)
            self._check_local_search(x_new, f_new, stuck)

            if f_new < f:
                self._add_local_solution(x_new, f_new)
            else:
                self._opt_method = old_method
                self._add_local_solution(x, f)

    def _local1(self, function: Function) -> None:
        x0 = self._best_x.copy()
        x, f = self._local_search(x0, function)
        self._evaluate_local_search(x, f, x0, self._best_stuck, function)

    def _local2(self, function: Function) -> None:
        # Offspring are fresh individuals (stagnation counter 0)
        x0, _ = self._offspring_start()
        x, f = self._local_search(x0, function)
        self._evaluate_local_search(x, f, x0, 0, function)

    def _iterate(self, function: Function) -> None:
        self._check_diversity(function)
        self._combination_method(function)
        self._update_population(function)

        if self._apply_local_search:
            if self._last_best_local == 0:
                self._local1(function)
                if len(self._local_solutions) > 1:
                    self._local2(function)

            elif len(self._local_solutions) == 0:
                if self._local_fit_evals >= self.n1:
                    self._local1(function)

            elif self._local_fit_evals >= self.n2 and self._iterations % self.n2 == 0:
                self._local2(function)

            self._local_fit_evals = 0

        if self._last_restart_local >= self.n_change:
            self._apply_local_search = True
            self._last_restart_local = 0

        self._iterations += 1


class _EACOPTensor:
    """Tensorized (NumPy / CuPy) execution of the EACOP operators.

    The population-level steps run as array operations on the space backend:
    the M initial candidates and the n (n - 1) offspring are evaluated in single
    batched calls, duplicates are replaced in batches (one per reference row, so
    the replacement order is preserved), and the go-beyond walks of all improving
    individuals advance in lockstep, since each walk only depends on its own parent
    and child. The local search stays sequential: `scipy.optimize.minimize` runs
    on the host and evaluates one point at a time on the backend.

    The algorithm is the same as in the CPU classes; only the order in which the
    random numbers are drawn differs, so runs are not draw-for-draw identical.

    """

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles the bounds on the space backend and resets the search.

        Args:
            space: A tensorized SingleObjectiveSpace object.

        """

        super().compile(space)

        self._xp = space.env.xp.__wrapped__
        self._dtype = self._xp.dtype(space.env.dtype)
        self._lb_d = self._xp.asarray(self._lb, dtype=self._dtype)
        self._ub_d = self._xp.asarray(self._ub, dtype=self._dtype)
        self._pairs_cache = None

        self.global_best_position = self._xp.zeros(self._shape, dtype=self._dtype)
        self.global_best_fit = self._xp.asarray(self._xp.inf, dtype=self._dtype)

    def _rand(self, shape):
        return self._xp.random.random(shape).astype(self._dtype)

    def _randint(self, low: int, high: int) -> int:
        return int(self._xp.random.randint(low, high + 1))

    def _clip(self, values):
        return self._xp.clip(values, self._lb_d, self._ub_d)

    def _as_backend(self, x):
        return self._xp.asarray(x, dtype=self._dtype)

    def _fitness_batch(self, function: Function, X):
        """Evaluates the rows of `X` in a single batched call."""
        self._local_fit_evals += X.shape[0]
        F = function(X.reshape((X.shape[0],) + self._shape), xp=self._xp)

        return self._xp.asarray(F, dtype=self._dtype).reshape(-1)

    def _fitness(self, function: Function, x) -> float:
        return float(self._fitness_batch(function, x.reshape(1, -1))[0])

    def _objective(self, function: Function):
        """Scalar objective of a flat host vector, evaluated as a batch of one."""
        xp, shape = self._xp, (1,) + self._shape

        def objective(x):
            X = xp.asarray(x, dtype=self._dtype).reshape(shape)
            return float(function(X, xp=xp).reshape(-1)[0])

        return objective

    def _generate(self, k: int):
        xp, lb, ub = self._xp, self._lb_d, self._ub_d

        if self.creation_method == "uniform":
            return lb + (ub - lb) * self._rand((k, self._dim))

        if self.creation_method == "logarithmic":
            # Negative lower bounds: magnitude in [e^-5, ub] with a random sign
            R, S = self._rand((k, self._dim)), self._rand((k, self._dim))
            negative = lb < 0
            low = xp.where(negative, -5.0, xp.log(xp.where(negative, 1.0, lb)))
            value = xp.exp(low + (xp.log(ub) - low) * R)
            return xp.where(negative & (S > 0.5), -value, value).astype(self._dtype)

        return self._as_backend(super()._generate(k))

    def _pairs(self, n: int):
        if self._pairs_cache is None or self._pairs_cache[0] != n:
            J, ab = super()._pairs(n)
            self._pairs_cache = (
                n,
                self._xp.asarray(J),
                self._xp.asarray(ab, dtype=self._dtype),
            )

        return self._pairs_cache[1:]

    def _create_individuals(self, space, function: Function) -> None:
        xp, n_ind, m = self._xp, space.n_agents, self.coeff or 10 * self._dim

        P = self._generate(m)
        F = self._fitness_batch(function, P)
        order = xp.argsort(F, kind="stable")
        P, F = P[order], F[order]

        n = int(round(n_ind / 2.0))
        idx = list(range(n)) + [self._randint(n, m - 1) for _ in range(n_ind - n)]
        idx = xp.asarray(idx)

        self._X, self._f = P[idx].copy(), F[idx].copy()
        self._stuck = xp.zeros(n_ind, dtype=xp.int64)
        self._sort()

        self._set_best(self._X[0], self._f[0], 0)
        self._initialized = True

    def _check_diversity(self, function: Function) -> None:
        xp, n = self._xp, len(self._f)
        for i in range(n - 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                values = xp.abs((self._X[i] - self._X[i + 1 :]) / self._X[i + 1 :])
                close = xp.max(values, axis=1) < self.epsilon

            # Rows compared with x_i are only replaced after their comparison, so
            # the replacements of one reference row can be generated in a batch
            j = xp.flatnonzero(close) + i + 1
            if j.size:
                X_new = self._generate(int(j.size))
                self._X[j] = X_new
                self._f[j] = self._fitness_batch(function, X_new)
                self._stuck[j] = 0

    def _update_population(self, function: Function) -> None:
        xp = self._xp
        improved = self._off_f[:, 0] < self._f
        idx = xp.flatnonzero(improved)

        if idx.size:
            x_pr, f_pr = self._X[idx].copy(), self._f[idx].copy()
            x_ch, f_ch = self._off_X[idx, 0].copy(), self._off_f[idx, 0].copy()
            lambd = xp.ones(int(idx.size), dtype=self._dtype)
            improvement = xp.ones(int(idx.size), dtype=xp.int64)

            # Every walk goes on while its own child keeps improving
            active = f_ch < f_pr
            while bool(active.any()):
                a = xp.flatnonzero(active)
                R = self._rand((int(a.size), self._dim))
                x_new = self._beyond_step(x_pr[a], x_ch[a], lambd[a][:, None], R)
                f_new = self._fitness_batch(function, x_new)

                x_pr[a], f_pr[a], x_ch[a], f_ch[a] = x_ch[a], f_ch[a], x_new, f_new

                improvement[a] += 1
                halve = active & (improvement == 2)
                lambd = xp.where(halve, lambd / 2.0, lambd).astype(self._dtype)
                improvement = xp.where(halve, 0, improvement)
                active = f_ch < f_pr

            self._X[idx], self._f[idx] = x_pr, f_pr

        self._stuck = xp.where(improved, 0, self._stuck + 1)

        stuck = xp.flatnonzero((~improved) & (self._stuck > self.n_change))
        if stuck.size:
            X_new = self._generate(int(stuck.size))
            self._X[stuck] = X_new
            self._f[stuck] = self._fitness_batch(function, X_new)
            self._stuck[stuck] = 0

        self._sort()
        self._after_population()

    def _write_back(self, space) -> None:
        xp, n = self._xp, len(self._f)
        space.X[:n] = self._X.reshape((n,) + self._shape).astype(space.X.dtype)
        space.F[:n] = self._f.astype(space.F.dtype)

        self.global_best_position = self._best_x.reshape(self._shape)
        self.global_best_fit = xp.asarray(self._best_f, dtype=self._dtype)

        space.best_agent.position = self.global_best_position.reshape(
            space.best_agent.position.shape
        )
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())


class BEACOPTensor(_EACOPTensor, BEACOP, TensorizedOptimizer):
    """Tensorized bEACOP (NumPy / CuPy); see `BEACOP` and `_EACOPTensor`."""


class IEACOPTensor(_EACOPTensor, IEACOP, TensorizedOptimizer):
    """Tensorized iEACOP (NumPy / CuPy); see `IEACOP` and `_EACOPTensor`."""
