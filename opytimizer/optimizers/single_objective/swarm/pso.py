"""Particle Swarm Optimization-based algorithms.
"""

import copy
import functools
import time
from typing import Any, Dict, List, Optional

import numpy as np

import opytimizer.math.random as r
import opytimizer.utils.constant as c
import opytimizer.utils.exception as e
from opytimizer.core import Optimizer, TensorizedOptimizer
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import _SingleObjectiveSpace, _SingleObjectiveTensorSpace
from opytimizer.utils import cuda, logging

logger = logging.get_logger(__name__)


class PSO(Optimizer):
    """A PSO class, inherited from Optimizer.

    This is the designed class to define PSO-related
    variables and methods.

    References:
        J. Kennedy, R. C. Eberhart and Y. Shi. Swarm intelligence.
        Artificial Intelligence (2001).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> PSO.")

        super().__init__()

        self.w = 0.7
        self.c1 = 1.7
        self.c2 = 1.7

        self.build(params)

        logger.info("Class overrided.")

    @property
    def w(self) -> float:
        """Inertia weight."""

        return self._w

    @w.setter
    def w(self, w: float) -> None:
        if not isinstance(w, (float, int)):
            raise e.TypeError("`w` should be a float or integer")
        if w < 0:
            raise e.ValueError("`w` should be >= 0")

        self._w = w

    @property
    def c1(self) -> float:
        """Cognitive constant."""

        return self._c1

    @c1.setter
    def c1(self, c1: float) -> None:
        if not isinstance(c1, (float, int)):
            raise e.TypeError("`c1` should be a float or integer")
        if c1 < 0:
            raise e.ValueError("`c1` should be >= 0")

        self._c1 = c1

    @property
    def c2(self) -> float:
        """Social constant."""

        return self._c2

    @c2.setter
    def c2(self, c2: float) -> None:
        if not isinstance(c2, (float, int)):
            raise e.TypeError("`c2` should be a float or integer")
        if c2 < 0:
            raise e.ValueError("`c2` should be >= 0")

        self._c2 = c2

    @property
    def local_position(self) -> np.ndarray:
        """Array of velocities."""

        return self._local_position

    @local_position.setter
    def local_position(self, local_position: np.ndarray) -> None:
        if not isinstance(local_position, np.ndarray):
            raise e.TypeError("`local_position` should be a numpy array")

        self._local_position = local_position

    @property
    def velocity(self) -> np.ndarray:
        """Array of velocities."""

        return self._velocity

    @velocity.setter
    def velocity(self, velocity: np.ndarray) -> None:
        if not isinstance(velocity, np.ndarray):
            raise e.TypeError("`velocity` should be a numpy array")

        self._velocity = velocity

    def compile(self, space: _SingleObjectiveSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.local_position = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )
        self.velocity = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )

    def evaluate(self, space: _SingleObjectiveSpace, function: Function) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object that will be used as the objective function.

        """

        for i, agent in enumerate(space.agents):
            fit = function(agent.position)
            if fit < agent.fit:
                agent.fit = fit
                self.local_position[i] = copy.deepcopy(agent.position)

            if agent.fit < space.best_agent.fit:
                space.best_agent.position = copy.deepcopy(self.local_position[i])
                space.best_agent.fit = copy.deepcopy(agent.fit)
                space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveSpace) -> None:
        """Wraps Particle Swarm Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """

        for i, agent in enumerate(space.agents):
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()

            # Updates agent's velocity (p. 294)
            self.velocity[i] = (
                self.w * self.velocity[i]
                + self.c1 * r1 * (self.local_position[i] - agent.position)
                + self.c2 * r2 * (space.best_agent.position - agent.position)
            )

            # Updates agent's position (p. 294)
            agent.position += self.velocity[i]


_PSO_KERNELS_SRC = (
    cuda.PHILOX_SRC
    + r"""
// Each thread moves 2 variables, which use the 4 random words of a Philox call
extern "C" __global__
void move_particles(
    REAL* __restrict__ x,
    REAL* __restrict__ velocity,
    const REAL* __restrict__ local,
    const REAL* __restrict__ best,
    const unsigned int* __restrict__ key,
    const unsigned int iteration,
    const REAL w,
    const REAL c1,
    const REAL c2,
    const int n_agents,
    const int n_features
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t) n_agents * n_features;
    if (2 * idx >= n) return;

    unsigned int r[4] = {(unsigned int) idx, (unsigned int) (idx >> 32), iteration, 0u};
    philox(r, key[0], key[1]);

    for (int k = 0; k < 2; k++) {
        const size_t i = 2 * idx + k;
        if (i >= n) return;

        const REAL position = x[i];
        const REAL v = w * velocity[i]
            + c1 * uniform<REAL>(r[2 * k]) * (local[i] - position)
            + c2 * uniform<REAL>(r[2 * k + 1]) * (best[i % n_features] - position);
        velocity[i] = v;
        x[i] = position + v;
    }
}

extern "C" __global__
void update_local(
    const REAL* __restrict__ x,
    const REAL* __restrict__ fit,
    REAL* __restrict__ local,
    const REAL* __restrict__ local_fit,
    REAL* __restrict__ new_local_fit,
    const int n_agents,
    const int n_features
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n_agents * n_features) return;

    const int agent = idx / n_features;
    const bool improved = fit[agent] < local_fit[agent];

    if (improved) local[idx] = x[idx];
    if (idx % n_features == 0) {
        new_local_fit[agent] = improved ? fit[agent] : local_fit[agent];
    }
}
"""
)


class PSOCuda(Optimizer, TensorizedOptimizer):
    """A PSOCuda class, inherited from Optimizer and TensorizedOptimizer.

    PSO with CuPy RawKernels.

    References:
        J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
        Parallel random numbers: As easy as 1, 2, 3.
        International Conference for High Performance Computing (2011).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        logger.info("Overriding class: Optimizer -> PSOCuda.")
        super().__init__()

        self.w = 0.7
        self.c1 = 1.7
        self.c2 = 1.7

        # Persistent GPU-resident state, populated in `compile`.
        self.position = None  # current particle positions (n_a, n_v)
        self.velocity = None  # particle velocities (n_a, n_v,)
        self.local_position = None  # personal-best (pbest) position (n_a, n_v)
        self.fit = None  # fitness of `self.position` (n_a,)
        self.local_fit = None  # personal-best fitness  (n_a,)
        self.global_best_position = None  # gbest position  (n_v, n_d)
        self.global_best_fit = None  # gbest fitness  scalar tensor

        self._xp = None  # concrete array module, NOT the proxy
        self._dtype = None
        self._key = None  # key of the random numbers, stored on the device
        self._iteration = 0

        self.build(params)

        logger.info("Class overrided.")

    @property
    def w(self) -> float:
        return self._w

    @w.setter
    def w(self, w: float) -> None:
        if not isinstance(w, (float, int)):
            raise e.TypeError("`w` should be a float or integer")
        if w < 0:
            raise e.ValueError("`w` should be >= 0")
        self._w = w

    @property
    def c1(self) -> float:
        return self._c1

    @c1.setter
    def c1(self, c1: float) -> None:
        if not isinstance(c1, (float, int)):
            raise e.TypeError("`c1` should be a float or integer")
        if c1 < 0:
            raise e.ValueError("`c1` should be >= 0")
        self._c1 = c1

    @property
    def c2(self) -> float:
        return self._c2

    @c2.setter
    def c2(self, c2: float) -> None:
        if not isinstance(c2, (float, int)):
            raise e.TypeError("`c2` should be a float or integer")
        if c2 < 0:
            raise e.ValueError("`c2` should be >= 0")
        self._c2 = c2

    @property
    def local_position(self):
        return self._local_position

    @local_position.setter
    def local_position(self, local_position) -> None:
        self._local_position = local_position

    @property
    def velocity(self):
        return self._velocity

    @velocity.setter
    def velocity(self, velocity) -> None:
        self._velocity = velocity

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        if not space.env.use_cuda:
            raise e.ValueError("`PSOCuda` requires a space with the `cupy` backend")

        xp = self._xp = space.env.xp.__wrapped__
        dtype = self._dtype = np.dtype(space.env.dtype)

        self.local_position = xp.array(space.X, dtype=dtype, order="C")
        self.velocity = xp.zeros(space.X.shape, dtype=dtype)
        self.local_fit = xp.full(space.n_agents, xp.inf, dtype=dtype)

        self.global_best_position = xp.zeros(space.X.shape[1:], dtype=dtype)
        self.global_best_fit = xp.asarray(xp.inf, dtype=dtype)

        # Builds the kernels. An infinite fitness is not an improvement, so only the
        # velocities have to be restored
        self._key = xp.zeros(2, dtype=np.uint32)
        self._move(self.local_position.copy(), self.local_position)
        self._update_bests(self.local_position, self.local_fit)
        self.velocity.fill(0)

        # A new run draws a new key, so it depends on the seed of `cupy.random`
        self._key = None

    def _run(self, name: str, n_threads: int, *args) -> None:
        """Launches a kernel.

        Args:
            name: Name of the kernel.
            n_threads: Number of threads that have work to do.
            args: Arguments of the kernel.

        """

        options = (f"-DREAL={cuda.real_type(self._dtype)}",)
        kernel = cuda.get_kernel(self._xp, _PSO_KERNELS_SRC, name, options)
        cuda.launch(kernel, n_threads, *args)

    def _move(self, X: Any, local_position: Any) -> None:
        """Updates velocities and positions in place.

        Args:
            X: Positions of the particles.
            local_position: Personal best positions.

        """

        n_agents = X.shape[0]

        self._run(
            "move_particles",
            (X.size + 1) // 2,
            X,
            self.velocity,
            local_position,
            self.global_best_position,
            self._key,
            np.uint32(self._iteration),
            self._dtype.type(self.w),
            self._dtype.type(self.c1),
            self._dtype.type(self.c2),
            np.int32(n_agents),
            np.int32(X.size // n_agents),
        )

    def _update_bests(self, X: Any, fit: Any) -> None:
        """Updates the personal bests and the global best.

        Args:
            X: Positions of the particles.
            fit: Fitness of the particles.

        """

        xp = self._xp
        n_agents = X.shape[0]
        local_fit = xp.empty_like(self.local_fit)

        self._run(
            "update_local",
            X.size,
            X,
            fit,
            self.local_position,
            self.local_fit,
            local_fit,
            np.int32(n_agents),
            np.int32(X.size // n_agents),
        )
        self.local_fit = local_fit

        self.global_best_position, self.global_best_fit = cuda.update_best(
            xp,
            self.local_position,
            self.local_fit,
            self.global_best_position,
            self.global_best_fit,
        )

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A TensorSpace object that will be evaluated.
            function: A Function object that will be used as the objective function.

        """

        xp = self._xp

        space.F = function(space.X, xp)
        if space.F.shape != space.X.shape[:1]:
            raise e.SizeError(
                f"`function` should return an array of shape {space.X.shape[:1]}, "
                f"but returned {space.F.shape}. The population has shape "
                f"{space.X.shape}, so its reductions should use `axis=(1, 2)`"
            )

        self._update_bests(
            xp.ascontiguousarray(space.X, dtype=self._dtype),
            xp.ascontiguousarray(space.F, dtype=self._dtype),
        )

        space.best_agent.position = self.global_best_position.reshape(
            space.best_agent.position.shape
        )
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveTensorSpace) -> None:
        """Wraps Particle Swarm Optimization over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """

        if self._key is None:
            self._key = cuda.random_key(self._xp)
            self._iteration = 0

        space.X = self._xp.ascontiguousarray(space.X, dtype=self._dtype)
        self._move(space.X, self.local_position)
        self._iteration += 1


@functools.lru_cache(maxsize=None)
def _get_pso_fused_step(xp):
    """Returns (and memoizes, per array module) a single CUDA kernel that performs
    the whole PSO move.


    Broadcasting is done by CuPy's elementwise machinery, so no explicit copies
    are needed:
        lbest, vel, x : (n_agents, n_variables, n_dimensions)
        gbest: (n_variables, n_dimensions) -> broadcast over agents
        r1, r2: (n_agents, n_variables, n_dimensions), one coefficient per element

    `vel` and `x` are OUTPUT parameters that are also read, i.e. both are
    updated in place. Per element this is the exact PSO rule:
        vel <- w * vel + c1 * r1 * (lbest - x) + c2 * r2 * (gbest - x)
        x   <- x + vel
    Bound clipping is intentionally NOT fused: the runner applies
    `space.clip_by_bound()` after `update`.
    """

    return xp.ElementwiseKernel(
        "T lbest, T gbest, T r1, T r2, T w, T c1, T c2",
        "T vel, T x",
        """
        T v = w * vel + c1 * r1 * (lbest - x) + c2 * r2 * (gbest - x);
        vel = v;
        x = x + v;
        """,
        "pso_tensor_fused_step",
    )


class PSOTensor(Optimizer, TensorizedOptimizer):
    """
    GPU/CPU-agnostic, fully tensorized implementation of PSO (single-objective),

    On CUDA (CuPy) the position/velocity update runs as one fused kernel and the
    random coefficients are drawn directly in the population dtype; on NumPy (or
    if the fused kernel cannot be built) it falls back to the portable
    buffer-based implementation.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        logger.info("Overriding class: Optimizer -> PSOTensor.")
        super().__init__()

        self.w = 0.7
        self.c1 = 1.7
        self.c2 = 1.7

        self.position = None
        self.velocity = None
        self.local_position = None
        self.fit = None
        self.local_fit = None
        self.global_best_position = None
        self.global_best_fit = None

        self._tmp_cognitive = None
        self._tmp_social = None
        self._r1 = None
        self._r2 = None

        # Populated in `compile`.
        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy
        self._use_fused = False  # True -> fused CUDA kernel, False -> portable path
        self._scalar_type = None  # numpy scalar type matching the population dtype

        self.build(params)

        logger.info("Class overrided.")

    @property
    def w(self) -> float:
        return self._w

    @w.setter
    def w(self, w: float) -> None:
        if not isinstance(w, (float, int)):
            raise e.TypeError("`w` should be a float or integer")
        if w < 0:
            raise e.ValueError("`w` should be >= 0")
        self._w = w

    @property
    def c1(self) -> float:
        return self._c1

    @c1.setter
    def c1(self, c1: float) -> None:
        if not isinstance(c1, (float, int)):
            raise e.TypeError("`c1` should be a float or integer")
        if c1 < 0:
            raise e.ValueError("`c1` should be >= 0")
        self._c1 = c1

    @property
    def c2(self) -> float:
        return self._c2

    @c2.setter
    def c2(self, c2: float) -> None:
        if not isinstance(c2, (float, int)):
            raise e.TypeError("`c2` should be a float or integer")
        if c2 < 0:
            raise e.ValueError("`c2` should be >= 0")
        self._c2 = c2

    @property
    def local_position(self):
        return self._local_position

    @local_position.setter
    def local_position(self, local_position) -> None:
        self._local_position = local_position

    @property
    def velocity(self):
        return self._velocity

    @velocity.setter
    def velocity(self, velocity) -> None:
        self._velocity = velocity

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        xp = space.env.xp
        dtype = space.env.dtype
        n_a = space.n_agents
        n_v = space.n_variables
        n_d = space.n_dimensions

        self.local_position = space.X.copy()
        self.velocity = xp.zeros((n_a, n_v, n_d), dtype=dtype)
        self.local_fit = xp.full(n_a, xp.inf, dtype=dtype)

        self.global_best_position = xp.zeros((n_v, n_d), dtype=dtype)
        self.global_best_fit = xp.asarray(xp.inf, dtype=dtype)

        self._lb = xp.asarray(space.lb, dtype=dtype).reshape(1, n_v, -1)
        self._ub = xp.asarray(space.ub, dtype=dtype).reshape(1, n_v, -1)

        self._dtype = dtype

        # Resolve the concrete module once.
        self._xp = xp.__wrapped__
        self._scalar_type = np.dtype(dtype).type
        self._use_fused = bool(space.env.use_cuda)

        self._tmp_cognitive = xp.empty((n_a, n_v, n_d), dtype=dtype)
        self._tmp_social = xp.empty((n_a, n_v, n_d), dtype=dtype)
        self._r1 = xp.empty((n_a, n_v, n_d), dtype=dtype)
        self._r2 = xp.empty((n_a, n_v, n_d), dtype=dtype)
        self._gbest_row = xp.empty((1, n_v, n_d), dtype=dtype)

        self._warmup(space)

    def _warmup(self, space: _SingleObjectiveTensorSpace) -> None:
        xp = space.env.xp
        n_a = space.n_agents
        dtype = self._dtype

        dummy_X = self.local_position.copy()
        dummy_local_position = self.local_position.copy()
        dummy_local_fit = self.local_fit.copy()
        dummy_F = xp.zeros(n_a, dtype=dtype)

        improved_mask = dummy_F < dummy_local_fit
        xp.copyto(dummy_local_position, dummy_X, where=improved_mask[:, None, None])
        xp.minimum(dummy_local_fit, dummy_F, out=dummy_local_fit)

        best_idx = xp.argmin(dummy_local_fit)
        best_fit_val = dummy_local_fit[best_idx]

        dummy_gbest_pos = self.global_best_position.copy()
        dummy_gbest_fit = self.global_best_fit.copy()

        improved_global = best_fit_val < dummy_gbest_fit
        candidate = dummy_local_position[best_idx]
        dummy_gbest_pos = xp.where(improved_global, candidate, dummy_gbest_pos)
        dummy_gbest_fit = xp.where(improved_global, best_fit_val, dummy_gbest_fit)

        xp.copyto(self._r1, xp.random.uniform(0.0, 1.0, self._r1.shape).astype(dtype))
        xp.copyto(self._r2, xp.random.uniform(0.0, 1.0, self._r2.shape).astype(dtype))
        xp.copyto(
            self._gbest_row,
            dummy_gbest_pos.reshape(1, space.n_variables, space.n_dimensions),
        )

        xp.subtract(dummy_local_position, dummy_X, out=self._tmp_cognitive)
        self._tmp_cognitive *= self._r1
        self._tmp_cognitive *= self.c1

        xp.subtract(self._gbest_row, dummy_X, out=self._tmp_social)
        self._tmp_social *= self._r2
        self._tmp_social *= self.c2

        dummy_velocity = xp.zeros_like(self.velocity)
        dummy_velocity *= self.w
        dummy_velocity += self._tmp_cognitive
        dummy_velocity += self._tmp_social

        dummy_X += dummy_velocity
        xp.clip(dummy_X, self._lb, self._ub, out=dummy_X)

        if self._use_fused:
            # Compile/load the fused kernel now so the first real iteration is
            # not slower than the rest. If it cannot be built or launched on this
            # CuPy/CUDA setup, degrade to the portable path instead of failing
            # the whole optimization.
            try:
                r = xp.random.random_sample((2, *self._r1.shape), dtype=dtype)
                scalar = self._scalar_type
                _get_pso_fused_step(self._xp)(
                    dummy_local_position,
                    dummy_gbest_pos,
                    r[0],
                    r[1],
                    scalar(self.w),
                    scalar(self.c1),
                    scalar(self.c2),
                    dummy_velocity,
                    dummy_X,
                )
            except Exception as exc:  # pragma: no cover - depends on CUDA runtime
                logger.warning(
                    "PSOTensor: fused CUDA kernel unavailable (%s). "
                    "Falling back to the portable implementation.",
                    exc,
                )
                self._use_fused = False

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function) -> None:
        xp = self._xp

        space.F = function(space.X, xp)
        improved_mask = space.F < self.local_fit

        xp.copyto(self.local_position, space.X, where=improved_mask[:, None, None])
        xp.minimum(self.local_fit, space.F, out=self.local_fit)

        best_idx = xp.argmin(self.local_fit)
        best_fit_val = self.local_fit[best_idx]

        improved_global = best_fit_val < self.global_best_fit
        candidate = self.local_position[best_idx]
        self.global_best_position = xp.where(
            improved_global, candidate, self.global_best_position
        )
        self.global_best_fit = xp.where(
            improved_global, best_fit_val, self.global_best_fit
        )

        space.best_agent.position = self.global_best_position.reshape(
            space.best_agent.position.shape
        )
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveTensorSpace) -> None:
        xp = self._xp

        if self._use_fused:
            # CUDA fast path: 1 RNG launch + 1 fused kernel per iteration.
            # It also keeps honouring `cupy.random.seed`, so seeded experiments stay
            r = xp.random.random_sample((2, *self._r1.shape), dtype=self._dtype)
            scalar = self._scalar_type
            _get_pso_fused_step(xp)(
                self.local_position,
                self.global_best_position,  # (n_v, n_d): broadcast over agents
                r[0],
                r[1],
                scalar(self.w),
                scalar(self.c1),
                scalar(self.c2),
                self.velocity,
                space.X,
            )
            return

        # Portable path (NumPy, or CuPy without the fused kernel).
        # Fill pre-allocated random buffers in-place
        xp.copyto(self._r1, xp.random.uniform(0.0, 1.0, self._r1.shape))
        xp.copyto(self._r2, xp.random.uniform(0.0, 1.0, self._r2.shape))

        # gbest as a (1, n_v) row, written into a reused buffer
        xp.copyto(
            self._gbest_row,
            self.global_best_position.reshape(1, space.n_variables, space.n_dimensions),
        )

        # cognitive = c1 * r1 * (local_position - X)
        xp.subtract(self.local_position, space.X, out=self._tmp_cognitive)
        self._tmp_cognitive *= self._r1
        self._tmp_cognitive *= self.c1

        # social = c2 * r2 * (gbest - X)
        xp.subtract(self._gbest_row, space.X, out=self._tmp_social)
        self._tmp_social *= self._r2
        self._tmp_social *= self.c2

        # velocity = w*velocity + cognitive + social
        self.velocity *= self.w
        self.velocity += self._tmp_cognitive
        self.velocity += self._tmp_social

        space.X += self.velocity


class AIWPSO(PSO):
    """An AIWPSO class, inherited from PSO.

    This is the designed class to define AIWPSO-related
    variables and methods.

    References:
        A. Nickabadi, M. M. Ebadzadeh and R. Safabakhsh.
        A novel particle swarm optimization algorithm with adaptive inertia weight.
        Applied Soft Computing (2011).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: PSO -> AIWPSO.")

        self.w_min = 0.1
        self.w_max = 0.9

        super(AIWPSO, self).__init__(params)

        logger.info("Class overrided.")

    @property
    def w_min(self) -> float:
        """Minimum inertia weight."""

        return self._w_min

    @w_min.setter
    def w_min(self, w_min: float) -> None:
        if not isinstance(w_min, (float, int)):
            raise e.TypeError("`w_min` should be a float or integer")
        if w_min < 0:
            raise e.ValueError("`w_min` should be >= 0")

        self._w_min = w_min

    @property
    def w_max(self) -> float:
        """Maximum inertia weight."""

        return self._w_max

    @w_max.setter
    def w_max(self, w_max: float) -> None:
        if not isinstance(w_max, (float, int)):
            raise e.TypeError("`w_max` should be a float or integer")
        if w_max < 0:
            raise e.ValueError("`w_max` should be >= 0")
        if w_max < self.w_min:
            raise e.ValueError("`w_max` should be >= `w_min`")

        self._w_max = w_max

    @property
    def fitness(self) -> List[float]:
        """List of fitnesses."""

        return self._fitness

    @fitness.setter
    def fitness(self, fitness: List[float]) -> None:
        if not isinstance(fitness, list):
            raise e.TypeError("`fitness` should be a list")

        self._fitness = fitness

    def _compute_success(self, agents: List[Agent]) -> None:
        """Computes the particles' success for updating inertia weight (eq. 16).

        Args:
            agents: List of agents.

        """

        p = 0

        for i, agent in enumerate(agents):
            if agent.fit < self.fitness[i]:
                p += 1

            self.fitness[i] = agent.fit

        self.w = (self.w_max - self.w_min) * (p / len(agents)) + self.w_min

    def update(self, space: _SingleObjectiveSpace, iteration: int) -> None:
        """Wraps Adaptive Inertia Weight Particle Swarm Optimization over all agents and variables.

        Args:
            space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace] containing agents and update-related information.
            iteration: Current iteration.

        """

        if iteration == 0:
            self.fitness = [agent.fit for agent in space.agents]

        for i, agent in enumerate(space.agents):
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()

            self.velocity[i] = (
                self.w * self.velocity[i]
                + self.c1 * r1 * (self.local_position[i] - agent.position)
                + self.c2 * r2 * (space.best_agent.position - agent.position)
            )

            agent.position += self.velocity[i]

        self._compute_success(space.agents)


class RPSO(PSO):
    """An RPSO class, inherited from Optimizer.

    This is the designed class to define RPSO-related
    variables and methods.

    References:
        M. Roder, G. H. de Rosa, L. A. Passos, A. L. D. Rossi and J. P. Papa.
        Harnessing Particle Swarm Optimization Through Relativistic Velocity.
        IEEE Congress on Evolutionary Computation (2020).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: PSO -> RPSO.")

        super(RPSO, self).__init__(params)

        logger.info("Class overrided.")

    @property
    def mass(self) -> np.ndarray:
        """Array of masses."""

        return self._mass

    @mass.setter
    def mass(self, mass: np.ndarray) -> None:
        if not isinstance(mass, np.ndarray):
            raise e.TypeError("`mass` should be a numpy array")

        self._mass = mass

    def compile(self, space: _SingleObjectiveSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.local_position = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )
        self.velocity = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )
        self.mass = r.generate_uniform_random_number(
            size=(space.n_agents, space.n_variables, space.n_dimensions)
        )

    def update(self, space: _SingleObjectiveSpace) -> None:
        """Wraps Relativistic Particle Swarm Optimization over all agents and variables.

        Args:
            space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace] containing agents and update-related information.

        """

        max_velocity = np.max(self.velocity)

        for i, agent in enumerate(space.agents):
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()

            # Updates current agent velocity (eq. 11)
            gamma = 1 / np.sqrt(1 - (max_velocity**2 / c.LIGHT_SPEED**2))
            self.velocity[i] = (
                self.mass[i] * self.velocity[i] * gamma
                + self.c1 * r1 * (self.local_position[i] - agent.position)
                + self.c2 * r2 * (space.best_agent.position - agent.position)
            )

            agent.position += self.velocity[i]


class SAVPSO(PSO):
    """An SAVPSO class, inherited from Optimizer.

    This is the designed class to define SAVPSO-related
    variables and methods.

    References:
        H. Lu and W. Chen.
        Self-adaptive velocity particle swarm optimization for solving constrained optimization problems.
        Journal of global optimization (2008).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: PSO -> SAVPSO.")

        super(SAVPSO, self).__init__(params)

        logger.info("Class overrided.")

    def update(self, space: _SingleObjectiveSpace) -> None:
        """Wraps Self-adaptive Velocity Particle Swarm Optimization over all agents and variables.

        Args:
            space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace] containing agents and update-related information.

        """

        positions = np.zeros(
            (space.agents[0].position.shape[0], space.agents[0].position.shape[1])
        )

        for agent in space.agents:
            positions += agent.position
        positions /= len(space.agents)

        for i, agent in enumerate(space.agents):
            idx = r.generate_integer_random_number(0, len(space.agents))

            # Updates current agent's velocity (eq. 8)
            r1 = r.generate_uniform_random_number()
            self.velocity[i] = (
                self.w
                * np.fabs(self.local_position[idx] - self.local_position[i])
                * np.sign(self.velocity[i])
                + r1 * (self.local_position[i] - agent.position)
                + (1 - r1) * (space.best_agent.position - agent.position)
            )

            agent.position += self.velocity[i]

            for j in range(agent.n_variables):
                r4 = r.generate_uniform_random_number(0, 1, agent.n_dimensions)

                agent.position[j] = np.where(
                    agent.position[j] > agent.ub[j],
                    positions[j] + 1 * r4 * (agent.ub[j] - positions[j]),
                    agent.position[j],
                )

                agent.position[j] = np.where(
                    agent.position[j] < agent.lb[j],
                    positions[j] + 1 * r4 * (agent.lb[j] - positions[j]),
                    agent.position[j],
                )


class VPSO(PSO):
    """A VPSO class, inherited from Optimizer.

    This is the designed class to define VPSO-related
    variables and methods.

    References:
        W.-P. Yang. Vertical particle swarm optimization algorithm and its application in soft-sensor modeling.
        International Conference on Machine Learning and Cybernetics (2007).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: PSO -> VPSO.")

        super(VPSO, self).__init__(params)

        logger.info("Class overrided.")

    @property
    def v_velocity(self) -> np.ndarray:
        """Array of vertical velocities."""

        return self._v_velocity

    @v_velocity.setter
    def v_velocity(self, v_velocity: np.ndarray) -> None:
        if not isinstance(v_velocity, np.ndarray):
            raise e.TypeError("`v_velocity` should be a numpy array")

        self._v_velocity = v_velocity

    def compile(self, space: _SingleObjectiveSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.local_position = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )
        self.velocity = np.zeros(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )
        self.v_velocity = np.ones(
            (space.n_agents, space.n_variables, space.n_dimensions)
        )

    def update(self, space: _SingleObjectiveSpace) -> None:
        """Wraps Vertical Particle Swarm Optimization over all agents and variables.

        Args:
            space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace] containing agents and update-related information.

        """

        for i, agent in enumerate(space.agents):
            r1 = r.generate_uniform_random_number()
            r2 = r.generate_uniform_random_number()

            # Updates current agent velocity (eq. 3)
            self.velocity[i] = (
                self.w * self.velocity[i]
                + self.c1 * r1 * (self.local_position[i] - agent.position)
                + self.c2 * r2 * (space.best_agent.position - agent.position)
            )

            # Updates current agent vertical velocity (eq. 4)
            velocity = self.velocity[i].reshape(-1, 1)
            self.v_velocity[i] -= (
                np.dot(velocity.T, self.v_velocity[i].reshape(-1, 1))
                / (np.dot(velocity.T, velocity) + c.EPSILON)
            ) * self.velocity[i]

            # Updates current agent position (eq. 5)
            r1 = r.generate_uniform_random_number()
            agent.position += r1 * self.velocity[i] + (1 - r1) * self.v_velocity[i]
