"""Covariance Matrix Adaptation Evolution Strategy-based algorithms.
"""

import copy
import math
import time
from typing import Any, Dict, Optional

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import Optimizer, TensorizedOptimizer
from opytimizer.core.function import Function
from opytimizer.core.space import _SingleObjectiveSpace, _SingleObjectiveTensorSpace
from opytimizer.utils import cuda, logging

logger = logging.get_logger(__name__)


def _randn(xp, size, dtype):
    """Standard-normal samples directly in `dtype`."""
    if xp.__name__ == "cupy":
        return xp.random.standard_normal(size, dtype=dtype)

    return xp.random.standard_normal(size).astype(dtype)


class CMAES(Optimizer):
    """A CMAES class, inherited from Optimizer.

    This is the designed class to define CMA-ES-related
    variables and methods.

    References:
        N. Hansen. The CMA evolution strategy: a comparing review.
        Towards a new evolutionary computation (2006).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> CMAES.")

        super().__init__()

        self.sigma = 0.5

        self.build(params)

        logger.info("Class overrided.")

    @property
    def sigma(self) -> float:
        """Overall standard deviation (step size)."""

        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float) -> None:
        if not isinstance(sigma, (float, int)):
            raise e.TypeError("`sigma` should be a float or integer")
        if sigma <= 0:
            raise e.ValueError("`sigma` should be > 0")

        self._sigma = sigma

    def compile(self, space: _SingleObjectiveSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """

        self.dim = space.n_variables * space.n_dimensions
        self.pop_size = space.n_agents
        self.mu = self.pop_size // 2

        # Recombination weights
        weights = np.log((self.pop_size + 1) / 2) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / np.sum(weights)
        self.mu_eff = np.sum(self.weights) ** 2 / np.sum(self.weights**2)

        self.chi_n = math.sqrt(self.dim) * (
            1 - 1 / (4 * self.dim) + 1 / (21 * self.dim**2)
        )

        # Step-size control parameters
        self.c_sigma = (self.mu_eff + 2) / (self.dim + self.mu_eff + 5)
        self.d_sigma = (
            1
            + 2 * max(math.sqrt((self.mu_eff - 1) / (self.dim + 1)) - 1, 0)
            + self.c_sigma
        )

        # Covariance matrix adaptation parameters
        self.c_c = (4 + self.mu_eff / self.dim) / (
            self.dim + 4 + 2 * self.mu_eff / self.dim
        )
        self.c_1 = 2 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1 - self.c_1,
            2
            * (self.mu_eff - 2 + 1 / self.mu_eff)
            / ((self.dim + 2) ** 2 + self.mu_eff),
        )

        self.decomp_per_iter = max(
            math.floor(1 / (self.c_1 + self.c_mu) / self.dim / 10), 1
        )

        # Evolution paths and matrix initialization
        self.iteration = 0
        self.C = np.eye(self.dim)
        self.C_invsqrt = np.eye(self.dim)
        self.B_ret = np.eye(self.dim)
        self.D_ret = np.eye(self.dim)

        self._transform = self.D_ret @ self.B_ret

        self.p_sigma = np.zeros(self.dim)
        self.p_c = np.zeros(self.dim)

        # Mean initialized as the center of the generated population
        all_positions = np.array([agent.position.flatten() for agent in space.agents])
        self.mean = np.mean(all_positions, axis=0)

    def evaluate(self, space: _SingleObjectiveSpace, function: Function) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object that will be used as the objective function.

        """

        for agent in space.agents:
            agent.fit = function(agent.position).squeeze()

            if agent.fit < space.best_agent.fit:
                space.best_agent.position = copy.deepcopy(agent.position)
                space.best_agent.fit = copy.deepcopy(agent.fit)
                space.best_agent.ts = int(time.time())

    def update(self, space: _SingleObjectiveSpace) -> None:
        """Wraps CMA-ES over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """

        self.iteration += 1

        agents_sorted = sorted(space.agents, key=lambda x: x.fit)
        pop_selected = np.array(
            [a.position.flatten() for a in agents_sorted[: self.mu]]
        )

        # Updates mean
        new_mean = self.mean + self.weights @ (pop_selected - self.mean)
        delta_mean = new_mean - self.mean

        # Updates evolution paths
        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2 - self.c_sigma) * self.mu_eff
        ) * (self.C_invsqrt @ delta_mean) / self.sigma

        norm_p_sigma = np.linalg.norm(self.p_sigma)
        h_sigma = (
            1.0
            if (
                norm_p_sigma / math.sqrt(1 - (1 - self.c_sigma) ** (2 * self.iteration))
                < (1.4 + 2 / (self.dim + 1)) * self.chi_n
            )
            else 0.0
        )

        self.p_c = (1 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2 - self.c_c) * self.mu_eff
        ) * delta_mean / self.sigma

        # Updates covariance matrix
        y = (pop_selected - self.mean) / self.sigma
        self.C = (
            (1 - self.c_1 - self.c_mu) * self.C
            + self.c_1
            * (
                np.outer(self.p_c, self.p_c)
                + (1 - h_sigma) * self.c_c * (2 - self.c_c) * self.C
            )
            + self.c_mu * (y.T * self.weights) @ y
        )

        # Updates step-size
        self.sigma = self.sigma * math.exp(
            min(1.0, self.c_sigma / self.d_sigma * (norm_p_sigma / self.chi_n - 1))
        )
        self.mean = new_mean

        # Matrix Decomposition
        if self.iteration % self.decomp_per_iter == 0:
            self.C = (self.C + self.C.T) / 2
            eigvals, eigvecs = np.linalg.eigh(self.C)
            eigvals = np.clip(eigvals, a_min=1e-8, a_max=None)

            sqrt_eig = np.sqrt(eigvals)
            self.C_invsqrt = (eigvecs * (1.0 / sqrt_eig)) @ eigvecs.T
            self.B_ret = eigvecs.T
            self.D_ret = eigvecs * sqrt_eig

            self._transform = self.D_ret @ self.B_ret

        # Generates new population
        Z = np.random.randn(self.pop_size, self.dim)
        new_positions = self.mean + self.sigma * (Z @ self._transform)

        for agent, new_pos in zip(space.agents, new_positions):
            agent.position = new_pos.reshape(agent.position.shape)


class CMAESTensor(Optimizer, TensorizedOptimizer):
    """A CMAESTensor class, inherited from Optimizer and TensorizedOptimizer.

    This is the designed class to define GPU/CPU-agnostic tensorized
    CMA-ES-related variables and methods.

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: Optimizer -> CMAESTensor.")

        super().__init__()

        self.sigma = 0.5
        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy

        self.build(params)

        logger.info("Class overrided.")

    @property
    def sigma(self) -> float:
        """Overall standard deviation (step size)."""

        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float) -> None:
        if not isinstance(sigma, (float, int)):
            raise e.TypeError("`sigma` should be a float or integer")
        if sigma <= 0:
            raise e.ValueError("`sigma` should be > 0")

        self._sigma = sigma

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        xp = space.env.xp
        self.dtype = space.env.dtype
        self.dim = space.n_variables * space.n_dimensions
        self.pop_size = space.n_agents
        self.mu = self.pop_size // 2

        weights = xp.log((self.pop_size + 1) / 2) - xp.log(
            xp.arange(1, self.mu + 1, dtype=self.dtype)
        )
        self.weights = (weights / xp.sum(weights)).astype(self.dtype)
        self.mu_eff = float(xp.sum(self.weights) ** 2 / xp.sum(self.weights**2))

        self.chi_n = math.sqrt(self.dim) * (
            1 - 1 / (4 * self.dim) + 1 / (21 * self.dim**2)
        )
        self.c_sigma = (self.mu_eff + 2) / (self.dim + self.mu_eff + 5)
        self.d_sigma = (
            1
            + 2 * max(math.sqrt((self.mu_eff - 1) / (self.dim + 1)) - 1, 0)
            + self.c_sigma
        )
        self.c_c = (4 + self.mu_eff / self.dim) / (
            self.dim + 4 + 2 * self.mu_eff / self.dim
        )
        self.c_1 = 2 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1 - self.c_1,
            2
            * (self.mu_eff - 2 + 1 / self.mu_eff)
            / ((self.dim + 2) ** 2 + self.mu_eff),
        )

        self.decomp_per_iter = max(
            math.floor(1 / (self.c_1 + self.c_mu) / self.dim / 10), 1
        )

        # Concrete module, resolved once. `space.env.xp` is a proxy whose every
        # attribute access goes through `__getattr__`.
        self._xp = xp.__wrapped__

        # Constants that depend only on the hyper-parameters, evaluated once on the
        # host.
        self._sqrt_cs = math.sqrt(self.c_sigma * (2 - self.c_sigma) * self.mu_eff)
        self._sqrt_cc = math.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff)
        self._cc_term = self.c_c * (2 - self.c_c)
        self._h_threshold = (1.4 + 2 / (self.dim + 1)) * self.chi_n
        self._sigma_rate = self.c_sigma / self.d_sigma
        self._cmu_weights = self.c_mu * self.weights  # c_mu folded into the weights

        self.iteration = 0
        self.C = xp.eye(self.dim, dtype=self.dtype)
        self.C_invsqrt = xp.eye(self.dim, dtype=self.dtype)
        self.B_ret = xp.eye(self.dim, dtype=self.dtype)
        self.D_ret = xp.eye(self.dim, dtype=self.dtype)

        # Cached D @ B (identity until the first decomposition); see `_adapt_distribution`.
        self._transform = xp.eye(self.dim, dtype=self.dtype)

        self.p_sigma = xp.zeros(self.dim, dtype=self.dtype)
        self.p_c = xp.zeros(self.dim, dtype=self.dtype)

        self.mean = xp.mean(space.X.reshape(self.pop_size, self.dim), axis=0)

        self._lb = xp.asarray(space.lb, dtype=self.dtype).reshape(
            1, space.n_variables, -1
        )
        self._ub = xp.asarray(space.ub, dtype=self.dtype).reshape(
            1, space.n_variables, -1
        )

        self.global_best_position = xp.zeros(
            (space.n_variables, space.n_dimensions), dtype=self.dtype
        )
        self.global_best_fit = xp.asarray(xp.inf, dtype=self.dtype)

    def evaluate(self, space: _SingleObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A TensorSpace object that will be evaluated.
            function: A Function object that will be used as the objective function.

        """

        xp = self._xp
        space.F = function(space.X, xp)

        best_idx = xp.argmin(space.F)
        best_fit_val = space.F[best_idx]

        improved_global = best_fit_val < self.global_best_fit
        candidate = space.X[best_idx]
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
        """Wraps CMA-ES over all agents and variables.

        Args:
            space: Space containing agents and update-related information.

        """

        self._adapt_distribution(space)
        self._sample(space)

    def _adapt_distribution(self, space: _SingleObjectiveTensorSpace) -> None:
        """Updates mean, evolution paths, covariance matrix and step size.

        Shared by `CMAESTensor` and `CMAESCuda`.
        """

        xp = self._xp
        self.iteration += 1

        flat_X = space.X.reshape(self.pop_size, self.dim)
        idx_sorted = xp.argsort(space.F)
        pop_selected = flat_X[idx_sorted[: self.mu]]

        # (pop_selected - mean) is needed twice (mean update and rank-mu update).
        y_raw = pop_selected - self.mean
        new_mean = self.mean + self.weights @ y_raw
        delta_mean = new_mean - self.mean

        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + self._sqrt_cs * (
            self.C_invsqrt @ delta_mean
        ) / self.sigma

        norm_p_sigma = xp.linalg.norm(self.p_sigma)

        # Heaviside function h_sigma
        h_limit = self._h_threshold * math.sqrt(
            1 - (1 - self.c_sigma) ** (2 * self.iteration)
        )
        h_sigma = (norm_p_sigma < h_limit).astype(self.dtype)

        self.p_c = (
            1 - self.c_c
        ) * self.p_c + h_sigma * self._sqrt_cc * delta_mean / self.sigma

        # Covariance update
        y = y_raw / self.sigma
        c_coef = (1 - self.c_1 - self.c_mu) + self.c_1 * (1 - h_sigma) * self._cc_term
        C = c_coef * self.C
        C += self.c_1 * xp.outer(self.p_c, self.p_c)
        C += (y.T * self._cmu_weights) @ y
        self.C = C

        self._sigma = self._sigma * xp.exp(
            xp.minimum(self._sigma_rate * (norm_p_sigma / self.chi_n - 1), 1.0)
        )
        self.mean = new_mean

        if self.iteration % self.decomp_per_iter == 0:
            self.C = (self.C + self.C.T) / 2
            eigvals, eigvecs = xp.linalg.eigh(self.C)
            eigvals = xp.clip(eigvals, a_min=1e-8, a_max=None)

            # Column scaling by broadcasting instead of `eigvecs @ xp.diag(s) @
            # eigvecs.T`: same values, without materializing the diagonal matrix
            sqrt_eig = xp.sqrt(eigvals)
            self.C_invsqrt = (eigvecs * (1.0 / sqrt_eig)) @ eigvecs.T
            self.B_ret = eigvecs.T
            self.D_ret = eigvecs * sqrt_eig

            # `D @ B` is a d x d x d product. It only changes when the covariance
            # is decomposed, so it is cached here
            self._transform = xp.matmul(self.D_ret, self.B_ret)

    def _sample(self, space: _SingleObjectiveTensorSpace) -> None:
        """Samples the next population: mean + sigma * (Z @ transform)."""

        xp = self._xp
        randn_buf = _randn(xp, (self.pop_size, self.dim), self.dtype)

        # Scale and shift in place on the GEMM result
        new_X = xp.matmul(randn_buf, self._transform)
        new_X *= self.sigma
        new_X += self.mean

        space.X = new_X.reshape(space.X.shape)


_CMAES_KERNELS_SRC = (
    cuda.PHILOX_SRC
    + r"""
#define TWO_PI 6.283185307179586
extern "C" __global__
void select_steps(
    const REAL* __restrict__ x,
    const long long* __restrict__ order,
    const REAL* __restrict__ mean,
    const REAL* __restrict__ sigma,
    const REAL* __restrict__ sqrt_weights,
    REAL* __restrict__ steps,
    const int mu,
    const int dim
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) mu * dim) return;

    const int rank = idx / dim;
    const int j = idx % dim;

    const REAL step = x[(size_t) order[rank] * dim + j] - mean[j];
    steps[idx] = sqrt_weights[rank] * step / sigma[0];
}

// Mean, evolution paths and step size.
extern "C" __global__
void update_paths(
    const REAL* __restrict__ step,  // weighted mean of the steps
    const REAL* __restrict__ white_step,  // the same one, without the covariance
    REAL* __restrict__ mean,
    REAL* __restrict__ p_sigma,
    REAL* __restrict__ p_c,
    REAL* __restrict__ rank_one, // last row of the rank-mu update
    const REAL* __restrict__ sigma,
    REAL* __restrict__ new_sigma,
    REAL* __restrict__ decay, // factor of the current covariance
    const double c_sigma,
    const double sqrt_cs,
    const double c_c,
    const double sqrt_cc,
    const double c_1,
    const double c_mu,
    const double h_limit,
    const double chi_n,
    const double sigma_rate,
    const double rank_one_scale,
    const int dim
) {
    __shared__ double sums[BLOCK];
    const int t = threadIdx.x;

    double sum = 0.0;
    for (int i = t; i < dim; i += BLOCK) {
        const REAL p = (REAL) (1.0 - c_sigma) * p_sigma[i]
            + (REAL) sqrt_cs * white_step[i];
        p_sigma[i] = p;
        sum += (double) p * p;
    }
    sums[t] = sum;
    for (int half = BLOCK / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) sums[t] += sums[t + half];
    }
    __syncthreads();

    const double norm = sqrt(sums[0]);
    const double h = norm < h_limit ? 1.0 : 0.0;

    for (int i = t; i < dim; i += BLOCK) {
        const REAL p = (REAL) (1.0 - c_c) * p_c[i] + (REAL) (h * sqrt_cc) * step[i];
        p_c[i] = p;
        rank_one[i] = (REAL) rank_one_scale * p;
        mean[i] += sigma[0] * step[i];
    }

    if (t == 0) {
        const double rate = min(sigma_rate * (norm / chi_n - 1.0), 1.0);
        new_sigma[0] = (REAL) (sigma[0] * exp(rate));
        decay[0] = (REAL) (1.0 - c_1 - c_mu + c_1 * (1.0 - h) * c_c * (2.0 - c_c));
    }
}

// A covariance that is not numerically positive definite has no Cholesky factor.
// The diagonal of the covariance is then increased, so the next
// decomposition succeeds, and `valid` tells `copy_factor` to keep the previous factor
extern "C" __global__
void check_factor(
    const REAL* __restrict__ factor,
    REAL* __restrict__ C,
    int* __restrict__ valid,
    const REAL jitter,
    const int dim
) {
    __shared__ int invalid[1];
    __shared__ REAL largest[BLOCK];
    const int t = threadIdx.x;
    const size_t stride = (size_t) dim + 1;

    if (t == 0) invalid[0] = 0;
    __syncthreads();

    REAL value = 0;
    for (int i = t; i < dim; i += BLOCK) {
        if (!(factor[i * stride] > 0)) invalid[0] = 1;
        value = max(value, C[i * stride]);
    }
    largest[t] = value;
    for (int half = BLOCK / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) largest[t] = max(largest[t], largest[t + half]);
    }
    __syncthreads();

    if (invalid[0]) {
        for (int i = t; i < dim; i += BLOCK) C[i * stride] += jitter * largest[0];
    }
    if (t == 0) valid[0] = !invalid[0];
}

extern "C" __global__
void copy_factor(
    const REAL* __restrict__ factor,
    const int* __restrict__ valid,
    REAL* __restrict__ current,
    const int dim
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) dim * dim || !valid[0]) return;

    current[idx] = factor[idx];
}

// Standard normal numbers (Box-Muller), and the mean, which the covariance is then
// added to. Each thread creates 2 variables
extern "C" __global__
void draw_normals(
    REAL* __restrict__ z,
    REAL* __restrict__ x,
    const REAL* __restrict__ mean,
    const unsigned int* __restrict__ key,
    const unsigned int iteration,
    const int n_agents,
    const int dim
) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t) n_agents * dim;
    if (2 * idx >= n) return;

    unsigned int r[4] = {(unsigned int) idx, (unsigned int) (idx >> 32), iteration, 0u};
    philox(r, key[0], key[1]);

    // Uniform number in (0, 1), whose 64 bits also reach the tails
    const double scale = 2.3283064365386963e-10;
    const double u = (r[0] + (r[1] + 0.5) * scale) * scale;
    const REAL radius = sqrt((REAL) -2 * (REAL) log((REAL) u));
    const REAL angle = (REAL) TWO_PI * uniform<REAL>(r[2]);

    z[2 * idx] = radius * cos(angle);
    x[2 * idx] = mean[2 * idx % dim];
    if (2 * idx + 1 < n) {
        z[2 * idx + 1] = radius * sin(angle);
        x[2 * idx + 1] = mean[(2 * idx + 1) % dim];
    }
}
"""
)


class CMAESCuda(CMAESTensor):
    """A CMAESCuda class, inherited from CMAESTensor.

    CMA-ES for speed on the GPU.
    * The covariance matrix is factorized by a Cholesky
    decomposition, which is much cheaper than the eigendecomposition. *

    Nothing is copied to the host during the optimization, and `cupy.random.seed`
    makes the runs reproducible.

    References:
        O. Krause, D. R. Arbones and C. Igel.
        CMA-ES with optimal covariance update and storage complexity.
        Advances in Neural Information Processing Systems (2016).

        J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
        Parallel random numbers: As easy as 1, 2, 3.
        International Conference for High Performance Computing (2011).

    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.

        """

        logger.info("Overriding class: CMAESTensor -> CMAESCuda.")

        super().__init__(params, **kwargs)

        self._factor = None  # Cholesky factor that samples the population
        self._key = None  # key of the random numbers, stored on the device

        logger.info("Class overrided.")

    def compile(self, space: _SingleObjectiveTensorSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        if not space.env.use_cuda:
            raise e.ValueError("`CMAESCuda` requires a space with the `cupy` backend")

        self._reset(space)

        # Builds the kernels with a whole iteration, and then restores the state
        X, F, sigma = space.X, space.F, self._sigma
        self._key = self._xp.zeros(2, dtype=np.uint32)
        space.F = self._xp.arange(self.pop_size, dtype=self.dtype)
        self._adapt_distribution(space)
        self._sample(space)
        cuda.update_best(
            self._xp,
            space.X,
            space.F,
            self.global_best_position,
            self.global_best_fit,
        )

        space.X, space.F, self._sigma = X, F, sigma
        self._reset(space)

    def _reset(self, space: _SingleObjectiveTensorSpace) -> None:
        """Creates the initial distribution.

        Args:
            space: A TensorSpace object containing meta-information.

        """

        super().compile(space)

        xp = self._xp
        real = np.dtype(self.dtype).type

        # Only used by `CMAESTensor`
        self.C_invsqrt = self.B_ret = self.D_ret = self._transform = None

        self._sigma = xp.asarray(self._sigma, dtype=self.dtype).reshape(())
        self._factor = xp.eye(self.dim, dtype=self.dtype)
        self._sqrt_weights = xp.sqrt(self.weights)

        # The rank-one update is an additional row of the rank-mu one. -> `c_mu` is null
        # when a single agent is selected, so it needs a floor
        eps = np.finfo(self.dtype).eps
        rate = max(self.c_mu, eps * self.c_1)
        self._rank_one_scale = math.sqrt(self.c_1 / rate)
        self._rate = xp.asarray(rate, dtype=self.dtype)
        self._one = xp.ones((), dtype=self.dtype)
        self._jitter = real(self.dim * eps)

        # A new run draws a new key, so it depends on the seed of `cupy.random`
        self._key = None

    def _run(self, name: str, n_threads: int, *args) -> None:
        """Launches a kernel.

        Args:
            name: Name of the kernel.
            n_threads: Number of threads that have work to do.
            args: Arguments of the kernel.

        """

        options = (
            f"-DREAL={cuda.real_type(self.dtype)}",
            f"-DBLOCK={cuda.BLOCK_SIZE}",
        )
        kernel = cuda.get_kernel(self._xp, _CMAES_KERNELS_SRC, name, options)
        cuda.launch(kernel, n_threads, *args)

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

        self.global_best_position, self.global_best_fit = cuda.update_best(
            xp,
            xp.ascontiguousarray(space.X, dtype=self.dtype),
            xp.ascontiguousarray(space.F, dtype=self.dtype),
            self.global_best_position,
            self.global_best_fit,
        )

        space.best_agent.position = self.global_best_position.reshape(
            space.best_agent.position.shape
        )
        space.best_agent.fit = self.global_best_fit
        space.best_agent.ts = int(time.time())

    def _adapt_distribution(self, space: _SingleObjectiveTensorSpace) -> None:
        """Updates mean, evolution paths, covariance matrix and step size.

        Args:
            space: Space containing the evaluated population.
        """

        from cupy import cublas
        from cupyx.scipy.linalg import solve_triangular

        xp = self._xp
        self.iteration += 1

        # Selected steps, and the row of the rank-one update
        rows = xp.empty((self.mu + 1, self.dim), dtype=self.dtype)
        self._run(
            "select_steps",
            self.mu * self.dim,
            xp.ascontiguousarray(space.X, dtype=self.dtype),
            xp.argsort(space.F),
            self.mean,
            self._sigma,
            self._sqrt_weights,
            rows,
            np.int32(self.mu),
            np.int32(self.dim),
        )
        step = self._sqrt_weights @ rows[: self.mu]
        white_step = solve_triangular(
            self._factor, step, lower=True, check_finite=False
        )

        h_limit = self._h_threshold * math.sqrt(
            1 - (1 - self.c_sigma) ** (2 * self.iteration)
        )
        sigma = xp.empty((), dtype=self.dtype)
        decay = xp.empty((), dtype=self.dtype)
        self._run(
            "update_paths",
            cuda.BLOCK_SIZE,
            step,
            white_step,
            self.mean,
            self.p_sigma,
            self.p_c,
            rows[self.mu],
            self._sigma,
            sigma,
            decay,
            np.float64(self.c_sigma),
            np.float64(self._sqrt_cs),
            np.float64(self.c_c),
            np.float64(self._sqrt_cc),
            np.float64(self.c_1),
            np.float64(self.c_mu),
            np.float64(h_limit),
            np.float64(self.chi_n),
            np.float64(self._sigma_rate),
            np.float64(self._rank_one_scale),
            np.int32(self.dim),
        )
        self._sigma = sigma

        # C = decay * C + c_mu * rows.T @ rows
        cublas.gemm("T", "N", rows, rows, out=self.C, alpha=self._rate, beta=decay)

        if self.iteration % self.decomp_per_iter == 0:
            self._decompose()

    def _decompose(self) -> None:
        """Updates the Cholesky factor of the covariance matrix."""

        from cupyx import errstate

        xp = self._xp

        with errstate(linalg="ignore"):
            factor = xp.linalg.cholesky(self.C)

        valid = xp.empty((), dtype=np.int32)
        self._run(
            "check_factor",
            cuda.BLOCK_SIZE,
            factor,
            self.C,
            valid,
            self._jitter,
            np.int32(self.dim),
        )
        self._run(
            "copy_factor",
            self.dim**2,
            factor,
            valid,
            self._factor,
            np.int32(self.dim),
        )

    def _sample(self, space: _SingleObjectiveTensorSpace) -> None:
        """Samples the next population: mean + sigma * (Z @ factor.T).

        Args:
            space: Space whose population is replaced.

        """

        from cupy import cublas

        xp = self._xp

        if self._key is None:
            self._key = cuda.random_key(xp)

        Z = xp.empty((self.pop_size, self.dim), dtype=self.dtype)
        X = xp.empty((self.pop_size, self.dim), dtype=self.dtype)
        self._run(
            "draw_normals",
            (Z.size + 1) // 2,
            Z,
            X,
            self.mean,
            self._key,
            np.uint32(self.iteration),
            np.int32(self.pop_size),
            np.int32(self.dim),
        )
        cublas.gemm("N", "T", Z, self._factor, out=X, alpha=self._sigma, beta=self._one)

        space.X = X.reshape(space.X.shape)
