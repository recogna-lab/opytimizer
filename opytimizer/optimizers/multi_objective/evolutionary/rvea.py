"""Reference Vector Guided Evolutionary Algorithm"""

import functools
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import (
    Environment,
    MultiObjectiveOptimizer,
    TensorizedMultiObjectiveOptimizer,
)
from opytimizer.core.function import Function
from opytimizer.core.space import _MultiObjectiveSpace, _MultiObjectiveTensorSpace
from opytimizer.utils import cuda, logging
from opytimizer.utils.operators import (
    CudaVariation,
    PolynomialMutation,
    PolynomialMutationTensor,
    SBXCrossover,
    SBXCrossoverTensor,
)

logger = logging.get_logger(__name__)

_ASSOCIATION_SRC = r"""
__device__ inline double cosine(const double* u, const double* v) {
    double total = 0;
    for (int m = 0; m < N_OBJ; m++) total += u[m] * v[m];
    return total;
}

__device__ inline float squared_distance(const float* u, const float* v) {
    float total = 0;
    for (int m = 0; m < N_OBJ; m++) {
        const float d = u[m] - v[m];
        total += d * d;
    }
    return total;
}

// The largest cosine is the smallest distance between unit vectors, which is much more
// accurate than the cosine in float32 when the vectors are close. If the two smallest
// distances cannot be told apart, the candidates are compared in float64, so the result
// is the same of a search that runs entirely in float64.
__device__ inline int closest_vector(
    const double* u, const double* V, const float* V32, int n_vectors, int skipped,
    double* best_cosine
) {
    float u32[N_OBJ];
    for (int m = 0; m < N_OBJ; m++) u32[m] = (float) u[m];

    float first = 1e30f, second = 1e30f;
    int best = 0;
    for (int j = 0; j < n_vectors; j++) {
        const float d = squared_distance(u32, V32 + (long long) j * N_OBJ);
        if (j == skipped || !(d < second)) continue;
        second = d < first ? first : d;
        best = d < first ? j : best;
        first = d < first ? d : first;
    }

    const float eps = 1.2e-7f;
    const float threshold =
        first + 8.0f * eps * (sqrtf(first) + eps + (N_OBJ + 4) * first);
    double value = -1.0;
    if (second > threshold) {
        value = cosine(u, V + (long long) best * N_OBJ);
    } else {
        for (int j = 0; j < n_vectors; j++) {
            if (j == skipped) continue;
            const float d = squared_distance(u32, V32 + (long long) j * N_OBJ);
            if (d > threshold) continue;
            const double c = cosine(u, V + (long long) j * N_OBJ);
            if (c > value) {
                value = c;
                best = j;
            }
        }
    }
    *best_cosine = value > 1.0 ? 1.0 : (value < -1.0 ? -1.0 : value);
    return best;
}

// Angle-penalized distance of a solution (eqs. 6-10), always in float64
template <typename T>
__device__ inline double penalized_distance(
    const T* f, const double* z, const double* V, const float* V32,
    const double* gammas, int n_vectors, double penalty, int* assignment
) {
    double u[N_OBJ], norm = 0;
    for (int m = 0; m < N_OBJ; m++) {
        u[m] = (double) f[m] - z[m];
        norm += u[m] * u[m];
    }
    norm = sqrt(norm);
    for (int m = 0; m < N_OBJ; m++) u[m] /= norm > 1e-10 ? norm : 1e-10;

    double c;
    const int j = closest_vector(u, V, V32, n_vectors, -1, &c);
    *assignment = j;
    return (1.0 + penalty * (acos(c) / (gammas[j] + 1e-10))) * norm;
}
"""

# The parents are two different survivors
_MATING_SRC = r"""
__device__ inline void select_parents(
    int pair, const unsigned int words[4], const int* n_survivors, int unused,
    int* first, int* second
) {
    distinct_pair(words, *n_survivors, first, second);
}
"""

_RVEA_KERNELS_SRC = (
    _ASSOCIATION_SRC
    + r"""
#define EMPTY 0xFFFFFFFFu

// Computes the APD of each candidate and the lowest one of each subpopulation
extern "C" __global__ void rank_candidates(
    const REAL* __restrict__ F, const double* __restrict__ z,
    const double* __restrict__ V, const float* __restrict__ V32,
    const double* __restrict__ gammas, const int* __restrict__ n_survivors,
    int* __restrict__ assignments, unsigned long long* __restrict__ distances,
    unsigned long long* lowest,
    double penalty, int n_agents, int n_candidates, int n_vectors
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_candidates) return;
    assignments[i] = -1;
    if (i >= *n_survivors && i < n_agents) return;

    int j;
    const double distance = penalized_distance<REAL>(
        F + (long long) i * N_OBJ, z, V, V32, gammas, n_vectors, penalty, &j
    );
    if (!isfinite(distance)) return;
    assignments[i] = j;
    distances[i] = (unsigned long long) __double_as_longlong(distance);
    atomicMin(lowest + j, distances[i]);
}

// Finds the elitist of each subpopulation, which is the first one in case of a tie
extern "C" __global__ void find_elitists(
    const int* __restrict__ assignments,
    const unsigned long long* __restrict__ distances,
    const unsigned long long* __restrict__ lowest, unsigned int* elitists,
    int n_candidates
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_candidates) return;
    const int j = assignments[i];
    if (j >= 0 && distances[i] == lowest[j]) atomicMin(elitists + j, (unsigned int) i);
}

// Writes the elitists of the non-empty subpopulations to the first positions of
// `rows`. Each block counts by itself the elitists that come before its own.
extern "C" __global__ void compact_elitists(
    const unsigned int* __restrict__ elitists, int* __restrict__ rows,
    int* __restrict__ n_survivors, int n_vectors
) {
    __shared__ int before[BLOCK_SIZE], total[BLOCK_SIZE], selected[BLOCK_SIZE];
    const int t = threadIdx.x, start = blockIdx.x * BLOCK_SIZE, j = start + t;

    int n_before = 0, n_total = 0;
    for (int k = t; k < n_vectors; k += BLOCK_SIZE) {
        const int is_selected = elitists[k] != EMPTY;
        n_total += is_selected;
        if (k < start) n_before += is_selected;
    }
    before[t] = n_before;
    total[t] = n_total;
    selected[t] = j < n_vectors && elitists[j] != EMPTY;
    __syncthreads();

    if (selected[t]) {
        int position = 0;
        for (int s = 0; s < BLOCK_SIZE; s++)
            position += before[s] + (s < t ? selected[s] : 0);
        rows[position] = elitists[j];
    }
    if (j == 0) {
        int k = 0;
        for (int s = 0; s < BLOCK_SIZE; s++) k += total[s];
        if (k == 0) rows[0] = 0;
        *n_survivors = k > 0 ? k : 1;
    }
}
"""
)


@functools.lru_cache(maxsize=None)
def _get_association_kernel(xp: Any, name: str, n_objectives: int) -> Any:
    """Returns (and memoizes) a fused kernel based on the closest reference vector."""
    in_params, out_params, operation = {
        "gammas": (
            "raw float64 V, raw float32 V32, int32 n_vectors",
            "float64 gamma",
            """
            closest_vector(&V[(long long) i * N_OBJ], &V[0], &V32[0], n_vectors, i, &gamma);
            gamma = acos(gamma);
            """,
        ),
        "distances": (
            "raw T F, raw float64 z, raw float64 V, raw float32 V32, "
            "raw float64 gammas, bool valid, int32 n_vectors, float64 penalty",
            "int32 assignment, float64 distance",
            """
            assignment = 0;
            distance = __longlong_as_double(0x7FF0000000000000LL);
            if (valid)
                distance = penalized_distance<T>(
                    &F[(long long) i * N_OBJ], &z[0], &V[0], &V32[0], &gammas[0],
                    n_vectors, penalty, &assignment
                );
            """,
        ),
    }[name]

    return xp.ElementwiseKernel(
        in_params,
        out_params,
        operation,
        name=f"opytimizer_rvea_{name}",
        preamble=f"#define N_OBJ {n_objectives}\n" + _ASSOCIATION_SRC,
    )


class RVEA(MultiObjectiveOptimizer):
    """
    RVEA class, inherited from MultiObjectiveOptimizer.

    References:
        R. Cheng, Y. Jin, M. Olhofer and B. Sendhoff, "A Reference Vector Guided Evolutionary
        Algorithm for Many-Objective Optimization," in IEEE Transactions on Evolutionary Computation,
        vol. 20, no. 5, pp. 773-791, Oct. 2016, doi: 10.1109/TEVC.2016.2519378.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        crossover_operator=None,
        mutation_operator=None,
        reference_vectors: np.ndarray = None,
        max_generations: int = 250,
        alpha: Union[float, int] = 2.0,
        fr: float = 0.1,
        **kwargs,
    ):
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Crossover operator. Defaults to SBX with eta = 30
                and crossover probability 1.0, as in Cheng et al. (2016).
            mutation_operator: Mutation operator. Defaults to the polynomial
                mutation with eta = 20 and rate 1 / n_variables.
            reference_vectors: Reference vectors, one per agent.
            max_generations: Number of generations t_max of the run, used by the
                penalty function and the adaptation frequency. It should match
                the stopping criterion.
            alpha: Rate of change of the penalty function.
            fr: Frequency of the reference vector adaptation (fraction of t_max).

        """

        super().__init__()

        logger.info("Overriding class: MultiObjectiveOptimizer -> RVEA (Default).")

        self.crossover_operator = crossover_operator or SBXCrossover(
            eta=30, rate=1.0, n_offspring=2
        )
        # The default mutation rate (1 / n_variables) is only known in `compile`
        self._default_mutation = mutation_operator is None
        self.mutation_operator = mutation_operator or PolynomialMutation(eta=20)
        self.reference_vectors = reference_vectors
        self.current_reference_vectors = reference_vectors.copy()
        self.max_generations = max_generations
        self.currentGeneration = 0
        self.z = None
        self.alpha = alpha
        self.fr = fr

        # Min. angle between each reference vector and its closest neighbour. It
        # only changes when the reference vectors are adapted, so it is cached
        # (see `_update_gammas`)
        self._gammas = None

        self.build(params)

    @property
    def max_generations(self) -> int:
        return self._max_generations

    @max_generations.setter
    def max_generations(self, value: int) -> None:
        if not isinstance(value, int):
            raise e.TypeError("`max_generations` should be an integer.")
        if value <= 0:
            raise e.ValueError("`max_generations` should be higher than 0.")

        self._max_generations = value

    @property
    def fr(self) -> float:
        return self._fr

    @fr.setter
    def fr(self, value: Union[int, float]) -> None:
        if not isinstance(value, (int, float)):
            raise e.TypeError("`fr` should be an integer or a float.")
        if value <= 0:
            raise e.ValueError("`fr` should be higher than 0.")

        self._fr = value

    @property
    def alpha(self) -> float:
        return self._alpha

    @alpha.setter
    def alpha(self, value: Union[float, int]) -> None:
        if not isinstance(value, (float, int)):
            raise e.TypeError("`alpha` should be a float or an integer.")
        if value <= 0:
            raise e.ValueError("`alpha` should be higher than 0.")

        self._alpha = float(value)

    def compile(self, space: _MultiObjectiveSpace):
        if len(self.reference_vectors) != space.n_agents:
            raise e.ValueError(
                "Error: The number of `reference_vectors` should be equal to the number of agents."
            )

        if self._default_mutation:
            self.mutation_operator.rate = 1.0 / space.n_variables

        rv = np.asarray(self.reference_vectors, dtype=float)
        self.reference_vectors = rv / np.linalg.norm(rv, axis=1, keepdims=True)
        self.current_reference_vectors = self.reference_vectors.copy()
        self._update_gammas()

    def _update_gammas(self) -> None:
        """Caches gamma_i, the smallest angle between V_i and any other reference vector."""
        ref_cos = np.clip(
            self.current_reference_vectors @ self.current_reference_vectors.T,
            -1.0,
            1.0,
        )
        ref_angles = np.arccos(ref_cos)
        np.fill_diagonal(ref_angles, np.inf)
        self._gammas = ref_angles.min(axis=1)

    def evaluate(self, space: _MultiObjectiveSpace, function: Function):

        all_fits = []
        for agent in space.agents:
            agent.fit = function(agent.position).squeeze()
            all_fits.append(agent.fit)
        all_fits = np.array(all_fits)
        self.z = np.min(all_fits, axis=0)

        self.evaluate = lambda: None

    def _adapt_reference_vectors(self, space: _MultiObjectiveSpace):
        """Reference vector adaptation strategy — Algorithm 3, eq. (11)."""
        fr_period = max(1, int(self.max_generations * self.fr))
        if self.currentGeneration % fr_period != 0:
            return

        fits = np.array([agent.fit for agent in space.agents])
        z_min = fits.min(axis=0)
        z_max = fits.max(axis=0)

        scale = z_max - z_min
        scale = np.where(scale < 1e-10, 1e-10, scale)

        adapted = self.reference_vectors * scale[None, :]
        norms = np.linalg.norm(adapted, axis=1, keepdims=True)
        self.current_reference_vectors = adapted / norms
        self._update_gammas()

    def update(self, space: _MultiObjectiveSpace, function: Function):
        """Performs one generation: offspring creation, selection and adaptation.

        Args:
            space: A MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        n_target = len(self.reference_vectors)
        n_cur = len(space.agents)

        # N offspring from random pairs, whatever the current population size:
        # every agent is equally likely to be a parent (Section III-B)
        num_pairs = (n_target + 1) // 2
        p1 = np.random.randint(0, n_cur, size=num_pairs)

        if n_cur > 1:
            p2 = (p1 + np.random.randint(1, n_cur, size=num_pairs)) % n_cur
        else:
            p2 = p1.copy()

        parent_indices = np.stack([p1, p2], axis=1)

        current_population = list(space.agents)

        for pair in parent_indices:
            offsprings = self.crossover_operator(
                parent1=space.agents[pair[0]],
                parent2=space.agents[pair[1]],
            )

            if (
                isinstance(offsprings, (list, tuple))
                and len(offsprings) > 0
                and isinstance(offsprings[0], (list, tuple))
            ):
                plain_offsprings = [item for sublist in offsprings for item in sublist]
            else:
                plain_offsprings = (
                    list(offsprings)
                    if isinstance(offsprings, (list, tuple))
                    else [offsprings]
                )

            for i in range(len(plain_offsprings)):
                plain_offsprings[i] = self.mutation_operator(plain_offsprings[i])
                plain_offsprings[i].fit = np.asarray(
                    function(plain_offsprings[i].position)
                ).squeeze()

            current_population.extend(plain_offsprings)

        N_pop = len(current_population)
        M = space.n_objectives

        # The selection always runs in float64
        fits = np.array([a.fit for a in current_population], dtype=np.float64)
        # Ideal point of the combined population P_t U Q_t (eq. 5)
        self.z = fits.min(axis=0)

        translated = fits - self.z
        norms = np.linalg.norm(translated, axis=1)
        safe_norms = np.maximum(norms, 1e-10)

        cos_matrix = (
            translated / safe_norms[:, None]
        ) @ self.current_reference_vectors.T
        cos_matrix = np.clip(cos_matrix, -1.0, 1.0)
        assignments = np.argmax(cos_matrix, axis=1)

        if self._gammas is None:
            self._update_gammas()
        gammas = self._gammas

        assigned_cosines = cos_matrix[np.arange(N_pop), assignments]
        assigned_angles = np.arccos(assigned_cosines)

        t_ratio = self.currentGeneration / self.max_generations
        P = M * (t_ratio**self.alpha) * (assigned_angles / gammas[assignments])

        apd_values = (1.0 + P) * norms

        # One elitist (lowest APD) per non-empty subpopulation (Algorithm 2)
        order = np.lexsort((apd_values, assignments))
        sorted_assignments = assignments[order]
        is_first = np.ones(len(order), dtype=bool)
        is_first[1:] = sorted_assignments[1:] != sorted_assignments[:-1]
        # Empty subpopulations select nobody, so the population may shrink
        space.agents = [current_population[i] for i in order[is_first]]

        self._adapt_reference_vectors(space)

        self.currentGeneration += 1


class RVEATensor(MultiObjectiveOptimizer, TensorizedMultiObjectiveOptimizer):
    """
    Backend-agnostic (NumPy/CuPy) tensorized implementation of RVEA.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        crossover_operator=None,
        mutation_operator=None,
        reference_vectors: np.ndarray = None,
        max_generations: int = 250,
        alpha: Union[float, int] = 2.0,
        fr: float = 0.1,
    ):
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Tensorized crossover operator. Defaults to SBX with
                eta = 30 and crossover probability 1.0, as in Cheng et al. (2016).
            mutation_operator: Tensorized mutation operator. Defaults to the
                polynomial mutation with eta = 20 and rate 1 / n_variables.
            reference_vectors: Reference vectors, one per agent.
            max_generations: Number of generations t_max of the run, used by the
                penalty function and the adaptation frequency. It should match
                the stopping criterion.
            alpha: Rate of change of the penalty function.
            fr: Frequency of the reference vector adaptation (fraction of t_max).

        """

        super().__init__()
        logger.info("Overriding class: MultiObjectiveOptimizer -> RVEA (Tensor).")

        # The environment of the operators is replaced by the space's in `compile`
        self.crossover_operator = crossover_operator or SBXCrossoverTensor(
            env=Environment("numpy", "float32"), eta=30, rate=1.0
        )
        # The default mutation rate (1 / n_variables) is only known in `compile`
        self._default_mutation = mutation_operator is None
        self.mutation_operator = mutation_operator or PolynomialMutationTensor(
            env=Environment("numpy", "float32"), eta=20
        )

        self.reference_vectors = reference_vectors
        self.current_reference_vectors = reference_vectors.copy()

        self.max_generations = max_generations
        self.currentGeneration = 0
        self.z = None
        self.alpha = alpha
        self.fr = fr

        self._gammas = None
        self._V_unit = None  # unit-norm copy of `current_reference_vectors`
        self._V_unit32 = None  # `_V_unit` in float32, used by the CUDA kernels
        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy
        self._use_kernels = False  # fused CUDA kernels available?
        self.dtype = None
        self._n_survivors = None  # device scalar K: rows [0, K) are survivors

        self.build(params)

        logger.info("Class overrided.")

    @property
    def max_generations(self) -> int:
        return self._max_generations

    @max_generations.setter
    def max_generations(self, value: int) -> None:
        if not isinstance(value, int):
            raise e.TypeError("`max_generations` should be an integer.")
        if value <= 0:
            raise e.ValueError("`max_generations` should be higher than 0.")
        self._max_generations = value

    @property
    def fr(self) -> float:
        return self._fr

    @fr.setter
    def fr(self, value: Union[int, float]) -> None:
        if not isinstance(value, (int, float)):
            raise e.TypeError("`fr` should be an integer or a float.")
        if value <= 0:
            raise e.ValueError("`fr` should be higher than 0.")
        self._fr = value

    @property
    def alpha(self) -> float:
        return self._alpha

    @alpha.setter
    def alpha(self, value: Union[float, int]) -> None:
        if not isinstance(value, (float, int)):
            raise e.TypeError("`alpha` should be a float or an integer.")
        if value <= 0:
            raise e.ValueError("`alpha` should be higher than 0.")
        self._alpha = float(value)

    def compile(self, space: _MultiObjectiveSpace):
        if len(self.reference_vectors) != space.n_agents:
            raise e.ValueError(
                "The number of `reference_vectors` must equal the number of agents."
            )

        xp = space.env.xp

        self._xp = xp.__wrapped__
        self._use_kernels = space.env.use_cuda
        self.dtype = xp.dtype(space.env.dtype)

        # The operators must run on the same backend as the space
        self.crossover_operator.env = space.env
        self.mutation_operator.env = space.env
        if self._default_mutation:
            self.mutation_operator.rate = 1.0 / space.n_variables

        # Every initial agent is a survivor
        self._n_survivors = self._xp.asarray(space.n_agents, dtype=self._xp.int64)

        self.reference_vectors = xp.asarray(self.reference_vectors, dtype=self.dtype)
        self.current_reference_vectors = xp.asarray(
            self.current_reference_vectors, dtype=self.dtype
        )

        self._update_gammas(xp)

    def _update_gammas(self, xp, max_elements: int = 1 << 24):
        """Caches the smallest angle between each reference vector and the others."""
        # Unit vectors and angles are kept in float64, as the APD selection
        V = self.current_reference_vectors.astype(xp.float64)
        norms = xp.linalg.norm(V, axis=1, keepdims=True)
        V = xp.ascontiguousarray(V / xp.maximum(norms, 1e-10))
        n_vectors, n_objectives = V.shape

        self._V_unit = V

        if self._use_kernels:
            self._V_unit32 = V.astype(xp.float32)
        if n_vectors == 1:
            self._gammas = xp.full(1, xp.inf)
            return
        if self._use_kernels:
            self._gammas = _get_association_kernel(self._xp, "gammas", n_objectives)(
                V, self._V_unit32, n_vectors, size=n_vectors
            )
            return

        # Blocks of rows, as the cosines between all pairs may not fit in memory
        chunk = max(1, max_elements // n_vectors)
        largest = xp.empty(n_vectors, dtype=xp.float64)
        for start in range(0, n_vectors, chunk):
            cosines = V[start : start + chunk] @ V.T
            rows = xp.arange(cosines.shape[0])
            cosines[rows, start + rows] = -xp.inf
            largest[start : start + chunk] = cosines.max(axis=1)
        self._gammas = xp.arccos(xp.clip(largest, -1.0, 1.0))

    def _penalty(self, n_objectives: int) -> float:
        """Penalty factor M * (t / t_max) ** alpha, which only depends on the host."""
        progress = self.currentGeneration / self.max_generations
        return n_objectives * progress**self.alpha

    def _compute_distances(
        self, F: Any, valid: Any, xp, max_elements: int = 1 << 24
    ) -> Tuple[Any, Any]:
        """Associates each solution with its closest reference vector.

        Args:
            F: Objective values of the solutions.
            valid: Mask of the solutions that take part in the selection.
            xp: Array module (numpy / cupy).
            max_elements: Maximum number of cosines that are stored at once.

        Returns:
            (Tuple[Any, Any]): Index of the closest reference vector and APD of each
                solution (infinite for the ones that are not valid), in float64.

        """
        n_vectors, n_objectives = self._V_unit.shape
        penalty = self._penalty(n_objectives)

        if self._use_kernels:
            return _get_association_kernel(self._xp, "distances", n_objectives)(
                xp.ascontiguousarray(F),
                self.z,
                self._V_unit,
                self._V_unit32,
                self._gammas,
                valid,
                n_vectors,
                penalty,
            )

        translated = F.astype(xp.float64) - self.z
        norms = xp.linalg.norm(translated, axis=1)
        unit = translated / xp.maximum(norms, 1e-10)[:, None]

        # Blocks of rows, as the matrix of cosines may not fit in memory
        chunk = max(1, max_elements // n_vectors)
        assignments = xp.empty(len(F), dtype=xp.int64)
        largest = xp.empty(len(F), dtype=xp.float64)
        for start in range(0, len(F), chunk):
            cosines = unit[start : start + chunk] @ self._V_unit.T
            xp.clip(cosines, -1.0, 1.0, out=cosines)
            closest = xp.argmax(cosines, axis=1)
            assignments[start : start + chunk] = closest
            largest[start : start + chunk] = cosines[xp.arange(len(closest)), closest]

        angles = xp.arccos(largest) / (self._gammas[assignments] + 1e-10)
        distances = (1.0 + penalty * angles) * norms

        return assignments, xp.where(valid, distances, xp.inf)

    def _find_elitists(self, assignments: Any, distances: Any, xp) -> Tuple[Any, Any]:
        """Finds the solution with the lowest APD of each subpopulation.

        Returns:
            (Tuple[Any, Any]): Index of the elitist of each reference vector and mask
                of the subpopulations that are not empty.

        """
        n_vectors, n_solutions = self._V_unit.shape[0], len(distances)

        is_finite = xp.isfinite(distances)
        distances = xp.where(is_finite, distances, xp.inf).view(xp.int64)
        lowest = xp.full(n_vectors, xp.iinfo(xp.int64).max, dtype=xp.int64)
        xp.minimum.at(lowest, assignments, distances)

        # The first solution is kept in case of a tie, which favors the parents
        candidates = xp.where(
            is_finite & (distances == lowest[assignments]),
            xp.arange(n_solutions),
            n_solutions,
        )
        elitists = xp.full(n_vectors, n_solutions, dtype=xp.int64)
        xp.minimum.at(elitists, assignments, candidates)

        return elitists, elitists < n_solutions

    def _select(
        self, space: _MultiObjectiveTensorSpace, X_off: Any, F_off: Any
    ) -> None:
        """Reference vector guided selection (Algorithm 2) over P_t U Q_t.

        The population receives the survivors first (one per non-empty subpopulation),
        followed by copies of them.

        Args:
            space: Space containing the parents.
            X_off: Decision variables of the offspring.
            F_off: Objective values of the offspring.

        """
        xp = self._xp
        n_agents, n_vectors = space.X.shape[0], self._V_unit.shape[0]
        F = xp.concatenate([space.F, F_off], axis=0)

        # The rows after the survivors repeat them, so only the survivors compete
        index = xp.arange(len(F))
        valid = (index < self._n_survivors) | (index >= n_agents)

        # Ideal point of the combined population (eq. 5)
        self.z = F.min(axis=0).astype(xp.float64)

        elitists, selected = self._find_elitists(
            *self._compute_distances(F, valid, xp), xp
        )

        # The last position receives the empty subpopulations and is not used
        position = xp.cumsum(selected)
        self._n_survivors = xp.maximum(position[-1], 1)
        survivors = xp.zeros(n_vectors + 1, dtype=xp.int64)
        survivors[xp.where(selected, position - 1, n_vectors)] = elitists
        rows = survivors[index[:n_vectors] % self._n_survivors]

        space.X = xp.concatenate([space.X, X_off], axis=0)[rows]
        space.F = F[rows]

    def _adapt_reference_vectors(self, F_agents: Any, xp):
        fr_period = max(1, int(self.max_generations * self.fr))
        if self.currentGeneration % fr_period != 0:
            return

        z_min = F_agents.min(axis=0)
        z_max = F_agents.max(axis=0)
        scale = xp.maximum(z_max - z_min, 1e-10)

        adapted = self.reference_vectors * scale
        norms = xp.linalg.norm(adapted, axis=1, keepdims=True)
        self.current_reference_vectors = adapted / xp.maximum(norms, 1e-10)
        self._update_gammas(xp)

    def evaluate(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        space.F = self._compute_fit(space, function, space.X)

        self.z = space.F.min(axis=0)

        self.evaluate = lambda: None

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates the offspring of random pairs of survivors.

        Every survivor (rows [0, K)) is equally likely to be a parent (Section III-B)
        and the parents of a pair are different. K stays on the device.
        """
        xp = self._xp
        n_survivors = self._n_survivors

        u = xp.random.random((2, space.X.shape[0] // 2))
        first = (u[0] * n_survivors).astype(xp.int64)
        shift = (u[1] * (n_survivors - 1)).astype(xp.int64)
        second = (first + 1 + shift) % n_survivors

        X_off = self.crossover_operator(
            space.X[first], space.X[second], space.lb, space.ub
        )
        X_off = xp.concatenate(X_off, axis=0)

        return self.mutation_operator(X_off, space.lb, space.ub).astype(
            self.dtype, copy=False
        )

    def update(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        """Performs one generation: offspring creation, selection and adaptation.

        Args:
            space: A tensorized MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        X_off = self._create_offspring(space)
        F_off = self._compute_fit(space, function, X_off)
        self._select(space, X_off, F_off)

        # Padding rows repeat survivors, so they do not change z_min / z_max
        self._adapt_reference_vectors(space.F, self._xp)
        self.currentGeneration += 1


class RVEACuda(RVEATensor):
    """
    RVEA with CuPy RawKernels.

    References:
        J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
        Parallel random numbers: As easy as 1, 2, 3.
        International Conference for High Performance Computing (2011).

    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        crossover_operator=None,
        mutation_operator=None,
        reference_vectors: np.ndarray = None,
        max_generations: int = 250,
        alpha: Union[float, int] = 2.0,
        fr: float = 0.1,
    ):
        super().__init__(
            params,
            crossover_operator,
            mutation_operator,
            reference_vectors,
            max_generations,
            alpha,
            fr,
        )
        logger.info("Overriding class: RVEATensor -> RVEA (CUDA).")

        # Populated in `compile`
        self._options = None  # constants of the kernels
        self._variation = None  # kernel that creates the offspring

    def compile(self, space: _MultiObjectiveSpace):
        if not space.env.use_cuda:
            raise e.ValueError("`RVEACuda` requires a space with the `cupy` backend")
        self._options = (
            f"-DREAL={cuda.real_type(space.env.dtype)}",
            f"-DN_OBJ={space.n_objectives}",
            f"-DBLOCK_SIZE={cuda.BLOCK_SIZE}",
        )

        super().compile(space)

        self._n_survivors = self._n_survivors.astype(np.int32)
        self._variation = CudaVariation(space, space.n_agents // 2, 2, _MATING_SRC)

        for name in (
            "rank_candidates",
            "find_elitists",
            "compact_elitists",
        ):
            self._get_kernel(name).compile()
        cuda.get_copy_kernel(self._xp, self.dtype, space.n_objectives).compile()

    def _get_kernel(self, name: str) -> Any:
        return cuda.get_kernel(self._xp, _RVEA_KERNELS_SRC, name, self._options)

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates the offspring of random pairs of survivors."""
        operators = self.crossover_operator, self.mutation_operator
        if not self._variation.supports(*operators):
            return super()._create_offspring(space)

        return self._variation(space.X, *operators, self._n_survivors)

    def _select(
        self, space: _MultiObjectiveTensorSpace, X_off: Any, F_off: Any
    ) -> None:
        """Reference vector guided selection (Algorithm 2) over P_t U Q_t."""
        xp = self._xp
        n_agents, n_objectives = space.F.shape
        F = xp.concatenate([space.F, F_off], axis=0)
        n_candidates = F.shape[0]

        # Ideal point of the combined population (eq. 5)
        self.z = F.min(axis=0).astype(xp.float64)

        assignments = xp.empty(n_candidates, dtype=np.int32)
        distances = xp.empty(n_candidates, dtype=np.uint64)
        # Every bit set: larger than any distance and than any index
        lowest = xp.empty(n_agents, dtype=np.uint64)
        lowest.data.memset_async(255, lowest.nbytes)
        elitists = xp.empty(n_agents, dtype=np.uint32)
        elitists.data.memset_async(255, elitists.nbytes)

        cuda.launch(
            self._get_kernel("rank_candidates"),
            n_candidates,
            F,
            self.z,
            self._V_unit,
            self._V_unit32,
            self._gammas,
            self._n_survivors,
            assignments,
            distances,
            lowest,
            np.float64(self._penalty(n_objectives)),
            np.int32(n_agents),
            np.int32(n_candidates),
            np.int32(n_agents),
        )
        cuda.launch(
            self._get_kernel("find_elitists"),
            n_candidates,
            assignments,
            distances,
            lowest,
            elitists,
            np.int32(n_candidates),
        )

        rows = xp.empty(n_agents, dtype=np.int32)
        n_survivors = xp.empty((), dtype=np.int32)
        cuda.launch(
            self._get_kernel("compact_elitists"),
            n_agents,
            elitists,
            rows,
            n_survivors,
            np.int32(n_agents),
        )
        self._n_survivors = n_survivors

        space.X, space.F = cuda.copy_rows(xp, space.X, X_off, F, rows, n_survivors)
