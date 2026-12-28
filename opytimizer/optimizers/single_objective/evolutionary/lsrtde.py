"""L-SRTDE: Success Rate-based Adaptive Differential Evolution"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Tuple

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import Function, Optimizer, TensorizedOptimizer
from opytimizer.core.space import _SingleObjectiveSpace, _SingleObjectiveTensorSpace
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


def _check_population_size(n_agents: int, N_min: int) -> None:
    """The mutation needs four different indexes, hence at least four agents."""

    if N_min < 4:
        raise e.ValueError("`N_min` should be >= 4")
    if n_agents < N_min:
        raise e.ValueError("`n_agents` should be >= `N_min`")


def _skip(xp: Any, idx: Any, *excluded: Any) -> Any:
    """Maps `idx`, drawn from a range without the `excluded` indexes, to the full range."""

    for exc in xp.sort(xp.stack(excluded), axis=0):
        idx = xp.where(idx >= exc, idx + 1, idx)

    return idx


def _select_indexes(
    xp: Any, fitness: Any, SR: Any, k_p: float
) -> Tuple[Any, Any, Any, Any]:
    """Picks r1, pbest, r2 and r3, all different from each other, for every trial.

    Args:
        xp: numpy or cupy module.
        fitness: Fitness of the newest population.
        SR: Success rate of the previous generation.
        k_p: Selective pressure.

    Returns:
        (Tuple[Any, Any, Any, Any]): Indexes r1 and r2 of the newest population, and
            pbest and r3 of the top population, which is sorted by fitness.

    """

    N_G = fitness.shape[0]
    u = xp.random.random_sample((4, N_G))

    r1 = (u[0] * N_G).astype(xp.int64)

    # pbest is one of the max(2, p_b * N) best solutions (eq. 10)
    n_best = xp.maximum(2, xp.floor(0.7 * xp.exp(-7.0 * SR) * N_G)).astype(xp.int64)
    pbest = (u[1] * (n_best - (r1 < n_best))).astype(xp.int64)
    pbest = _skip(xp, pbest, r1)

    # r2 follows the rank-based probabilities (eq. 6). The mass of the two excluded
    # ranks is removed from the draw and skipped afterwards.
    order = xp.argsort(fitness)
    rank = xp.empty_like(order)
    rank[order] = xp.arange(N_G)

    weights = xp.exp(-k_p * xp.arange(N_G) / N_G)
    upper = xp.cumsum(weights)
    lower = upper - weights

    first = xp.minimum(rank[r1], rank[pbest])
    last = xp.maximum(rank[r1], rank[pbest])
    mass = u[2] * (upper[-1] - weights[first] - weights[last])
    mass = xp.where(mass >= lower[first], mass + weights[first], mass)
    mass = xp.where(mass >= lower[last], mass + weights[last], mass)
    r2 = order[xp.minimum(xp.searchsorted(upper, mass, side="right"), N_G - 1)]

    r3 = _skip(xp, (u[3] * (N_G - 3)).astype(xp.int64), r1, pbest, r2)

    return r1, pbest, r2, r3


class LSRTDE(Optimizer):
    """
    References:
        V. Stanovov and E. Semenkin, "Success Rate-based Adaptive Differential Evolution L-SRTDE for CEC 2024 Competition,"
        2024 IEEE Congress on Evolutionary Computation (CEC), Yokohama, Japan, 2024.
    """

    def __init__(
        self,
        params: Dict = None,
        MAX_NFE: int = 100,
        H: int = 5,
        k_p: float = 3.0,
        N_min: int = 4,
    ):

        logger.info("Overriding class: Optimizer -> L-SRTDE (Default).")

        super().__init__()

        self.MAX_NFE = MAX_NFE
        self.H = H
        self.k_p = k_p
        self.N_min = N_min

        self.build(params)

        # Top population, sorted by fitness. The newest one is `space.agents`
        self.X_top = None
        self.F_top = None
        self.N_G = None
        self.N_init = None
        self.M_CR = None
        self.SR = None
        self.k: int = None
        self.n_c: int = None

        logger.info("Class overrided.")

    def compile(self, space: _SingleObjectiveSpace, **kwargs):
        _check_population_size(space.n_agents, self.N_min)

        self.N_G = space.n_agents
        self.N_init = space.n_agents
        self.M_CR = np.ones(self.H)
        self.SR = 0.5
        self.k = 0
        self.n_c = 0
        self.X_top = None
        self.F_top = None

    def _sample_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        """Samples F from the success rate (eq. 9) and CR from the historical memory."""

        m_F = 0.4 + 0.25 * np.tanh(5.0 * self.SR)
        F = np.random.normal(m_F, 0.02, self.N_G)
        invalid_mask = (F <= 0.0) | (F >= 1.0)
        while np.any(invalid_mask):
            F[invalid_mask] = np.random.normal(m_F, 0.02, int(np.sum(invalid_mask)))
            invalid_mask = (F <= 0.0) | (F >= 1.0)

        selected_indices = np.random.randint(0, self.H, size=self.N_G)
        CR = np.random.normal(self.M_CR[selected_indices], 0.05)

        return F, np.clip(CR, 0.0, 1.0)

    def _mutate(
        self,
        F: float,
        x_r1: np.ndarray,
        x_pbest: np.ndarray,
        x_r2: np.ndarray,
        x_r3: np.ndarray,
    ) -> np.ndarray:
        """r-new-to-ptop/n/t mutation (eq. 7).
        """

        return x_r1 + F * (x_pbest - x_r1) + F * (x_r2 - x_r3)

    def _crossover(
        self, CR: float, v: np.ndarray, x_r1: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Binomial crossover (eq. 2) and the rate of components that were replaced."""

        mask = np.random.uniform(size=x_r1.shape) <= CR
        mask.flat[np.random.randint(0, x_r1.size)] = True

        return np.where(mask, v, x_r1), float(np.mean(mask))

    def _repair(self, u: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
        """Samples again the components that are out of the bounds."""

        invalid_mask = (u < lb) | (u > ub)

        return np.where(invalid_mask, np.random.uniform(lb, ub, u.shape), u)

    def _update_memory(self, S_CR: np.ndarray, DELTA_F: np.ndarray) -> None:
        """Updates a memory cell with the weighted Lehmer mean (eq. 4-5)."""

        if len(S_CR) == 0:
            return

        # Without any improvement (only ties) there are no weights to be used
        sum_w_cr = np.sum(DELTA_F * S_CR)
        mean = np.sum(DELTA_F * S_CR**2) / sum_w_cr if sum_w_cr > 0 else 1.0

        self.M_CR[self.k] = 0.5 * (self.M_CR[self.k] + mean)
        self.k = (self.k + 1) % self.H

    def update(self, space: _SingleObjectiveSpace, function: Function):
        if self.X_top is None:
            space.agents.sort(key=lambda ag: ag.fit)
            self.X_top = np.array([ag.position for ag in space.agents])
            self.F_top = np.array([ag.fit for ag in space.agents], float).reshape(-1)

        lb = np.asarray(space.lb).reshape(-1, 1)
        ub = np.asarray(space.ub).reshape(-1, 1)

        f_new = np.array([ag.fit for ag in space.agents], float).reshape(-1)
        F, CR = self._sample_parameters()
        r1, pbest, r2, r3 = _select_indexes(np, f_new, self.SR, self.k_p)

        X_temp, F_temp, S_CR, DELTA_F = [], [], [], []

        for i in range(self.N_G):
            # The newest population changes inside the loop, so that a trial may
            # already use the solutions found by the previous ones
            base = space.agents[r1[i]]

            v = self._mutate(
                F[i],
                base.position,
                self.X_top[pbest[i]],
                space.agents[r2[i]].position,
                self.X_top[r3[i]],
            )
            u, CR_a = self._crossover(CR[i], v, base.position)
            u = self._repair(u, lb, ub).astype(base.position.dtype)
            f_u = float(np.squeeze(function(u)))

            if f_u <= base.fit:
                S_CR.append(CR_a)
                DELTA_F.append(float(np.squeeze(base.fit - f_u)))
                X_temp.append(u)
                F_temp.append(f_u)

                # It replaces the agent pointed by `n_c` instead of `r1` (eq. 8)
                agent = space.agents[self.n_c]
                agent.position = u.copy()
                agent.fit = f_u
                self.n_c = (self.n_c + 1) % self.N_G

                if f_u < space.best_agent.fit:
                    space.best_agent.position = copy.deepcopy(u)
                    space.best_agent.fit = f_u
                    space.best_agent.ts = int(time.time())

        self.SR = len(S_CR) / self.N_G
        self._update_memory(np.array(S_CR), np.array(DELTA_F))

        # Linear population size reduction
        N_target = int(
            np.round(
                ((self.N_min - self.N_init) / self.MAX_NFE) * function.n_calls
                + self.N_init
            )
        )
        self.N_G = min(self.N_G, max(self.N_min, N_target))

        if X_temp:
            self.X_top = np.concatenate([self.X_top, np.array(X_temp)])
            self.F_top = np.concatenate([self.F_top, np.array(F_temp)])
        keep = np.argsort(self.F_top, kind="stable")[: self.N_G]
        self.X_top = self.X_top[keep]
        self.F_top = self.F_top[keep]

        if self.N_G < len(space.agents):
            f_new = np.array([ag.fit for ag in space.agents], float).reshape(-1)
            keep = np.sort(np.argsort(f_new, kind="stable")[: self.N_G])
            space.agents = [space.agents[i] for i in keep]
            space.n_agents = self.N_G
            self.n_c %= self.N_G

        self._mark_evaluated(space, function)


class LSRTDETensor(Optimizer, TensorizedOptimizer):
    """Agnostic Tensorized L-SRTDE Implementation (NumPy/CuPy).

    All trials of a generation are built and evaluated at once, i.e., the newest
    population is only updated at the end of the generation.
    """

    def __init__(
        self,
        params: Dict = None,
        MAX_NFE: int = 100,
        H: int = 5,
        k_p: float = 3.0,
        N_min: int = 4,
    ):

        logger.info("Overriding class: Optimizer -> L-SRTDE (Tensor).")

        super().__init__()

        self.MAX_NFE = MAX_NFE
        self.H = H
        self.k_p = k_p
        self.N_min = N_min

        # Top population, sorted by fitness. The newest one is `space.X`
        self.X_top = None
        self.F_top = None
        self.N_G = None
        self.N_init = None
        self.M_CR = None
        # Device scalars, so that no iteration waits for the device
        self.SR = None
        self.k = None
        self.n_c = None
        self.dtype = None

        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy

        self.global_best_position = None
        self.global_best_fit = float("inf")

        self.build(params)

        logger.info("Class overrided.")

    def compile(self, space: _SingleObjectiveTensorSpace, **kwargs):
        _check_population_size(space.n_agents, self.N_min)

        xp = space.env.xp
        self._xp = xp.__wrapped__
        self.dtype = xp.dtype(space.env.dtype)

        self.N_G = space.n_agents
        self.N_init = space.n_agents
        self.M_CR = xp.ones(self.H, dtype=self.dtype)
        self.SR = xp.asarray(0.5, dtype=self.dtype)
        self.k = xp.zeros((), dtype=xp.int64)
        self.n_c = xp.zeros((), dtype=xp.int64)
        self.X_top = None
        self.F_top = None

        self._lb = xp.asarray(space.lb, dtype=self.dtype).reshape(1, -1, 1)
        self._ub = xp.asarray(space.ub, dtype=self.dtype).reshape(1, -1, 1)

        self.global_best_position = xp.zeros(space.X.shape[1:], dtype=self.dtype)
        self.global_best_fit = xp.asarray(xp.inf, dtype=self.dtype)

    def _update_best(self, space: _SingleObjectiveTensorSpace) -> None:
        """The best solution is always the first one of the top population."""

        self.global_best_position = self.X_top[0].copy()
        self.global_best_fit = self.F_top[0].copy()

        space.best_agent.position = self.global_best_position.reshape(
            space.best_agent.position.shape
        )
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function):
        # Only the initial population: `update` evaluates the following ones
        if self.X_top is not None:
            return

        space.F = function(space.X, xp=self._xp)

        order = self._xp.argsort(space.F)
        space.X = space.X[order]
        space.F = space.F[order]
        self.X_top = space.X.copy()
        self.F_top = space.F.copy()

        self._update_best(space)

    def _sample_parameters(self) -> Tuple[Any, Any]:
        """Samples F from the success rate (eq. 9) and CR from the historical memory."""

        xp = self._xp
        normal = xp.random.standard_normal((2, self.N_G)).astype(self.dtype)

        eps = float(np.finfo(self.dtype).eps)
        F = 0.4 + 0.25 * xp.tanh(5.0 * self.SR) + 0.02 * normal[0]
        F = xp.clip(F, eps, 1.0 - eps)

        selected = xp.random.randint(0, self.H, size=self.N_G)
        CR = xp.clip(self.M_CR[selected] + 0.05 * normal[1], 0.0, 1.0)

        return F, CR

    def _trial_vectors(self, X: Any, F: Any, CR: Any, indexes: Tuple) -> Tuple:
        """Mutation (eq. 7), binomial crossover (eq. 2) and bound repair.

        Returns:
            (Tuple): Trial vectors and their rates of replaced components.

        """

        xp = self._xp
        r1, pbest, r2, r3 = indexes
        N_G = X.shape[0]
        n_features = int(np.prod(X.shape[1:]))

        F = F.reshape(N_G, 1, 1)
        X_r1 = X[r1]
        V = X_r1 + F * (self.X_top[pbest] - X_r1) + F * (X[r2] - self.X_top[r3])

        mask = xp.random.random_sample((N_G, n_features)) <= CR[:, xp.newaxis]
        j_rand = xp.random.randint(0, n_features, size=N_G)
        mask[xp.arange(N_G), j_rand] = True
        CR_a = xp.mean(mask, axis=1).astype(self.dtype)

        U = xp.where(mask.reshape(X.shape), V, X_r1)
        rnd = xp.random.random_sample(X.shape).astype(self.dtype)
        U = xp.where(
            (U < self._lb) | (U > self._ub),
            self._lb + rnd * (self._ub - self._lb),
            U,
        )

        return U.astype(self.dtype), CR_a

    def _update_memory(self, success: Any, CR_a: Any, delta: Any) -> None:
        """Updates a memory cell with the weighted Lehmer mean (eq. 4-5)."""

        xp = self._xp

        # Without any improvement (only ties) there are no weights to be used
        delta = xp.where(success, delta, 0.0)
        sum_w_cr = xp.sum(delta * CR_a)
        mean = xp.where(
            sum_w_cr > 0,
            xp.sum(delta * CR_a**2) / xp.where(sum_w_cr > 0, sum_w_cr, 1.0),
            1.0,
        )

        has_success = xp.any(success)
        slot_mask = (xp.arange(self.H) == self.k) & has_success
        self.M_CR = xp.where(slot_mask, 0.5 * (self.M_CR + mean), self.M_CR).astype(
            self.dtype
        )
        self.k = xp.where(has_success, (self.k + 1) % self.H, self.k)

    def update(self, space: _SingleObjectiveTensorSpace, function: Function):
        xp = self._xp
        N_G = self.N_G

        F, CR = self._sample_parameters()
        indexes = _select_indexes(xp, space.F, self.SR, self.k_p)
        U, CR_a = self._trial_vectors(space.X, F, CR, indexes)
        f_U = function(U, xp=xp)

        f_base = space.F[indexes[0]]
        success = f_U <= f_base
        n_success = xp.sum(success)

        self.SR = (n_success / N_G).astype(self.dtype)
        self._update_memory(success, CR_a, xp.where(success, f_base - f_U, 0.0))

        # Successful trials take consecutive slots from `n_c` on, while the other
        # ones are written to an extra row that is thrown away
        slot = xp.where(success, (self.n_c + xp.cumsum(success) - 1) % N_G, N_G)
        X_new = xp.concatenate([space.X, U[:1]])
        F_new = xp.concatenate([space.F, f_U[:1]])
        X_new[slot] = U
        F_new[slot] = f_U
        space.X = X_new[:N_G]
        space.F = F_new[:N_G]

        # Linear population size reduction
        N_target = int(
            np.round(
                ((self.N_min - self.N_init) / self.MAX_NFE) * function.n_calls
                + self.N_init
            )
        )
        self.N_G = min(N_G, max(self.N_min, N_target))

        X_join = xp.concatenate([self.X_top, U])
        F_join = xp.concatenate([self.F_top, xp.where(success, f_U, xp.inf)])
        keep = xp.argsort(F_join)[: self.N_G]
        self.X_top = X_join[keep]
        self.F_top = F_join[keep]

        if self.N_G < N_G:
            keep = xp.sort(xp.argsort(space.F)[: self.N_G])
            space.X = space.X[keep]
            space.F = space.F[keep]
            space.agents = space.agents[: self.N_G]
            space.n_agents = self.N_G

        self.n_c = (self.n_c + n_success) % self.N_G

        self._update_best(space)
