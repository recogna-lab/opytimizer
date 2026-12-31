"""MOEA/D."""

import copy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import opytimizer.math.general as g
import opytimizer.utils.exception as e
from opytimizer.core import (
    Environment,
    MultiObjectiveOptimizer,
    TensorizedMultiObjectiveOptimizer,
)
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import _MultiObjectiveSpace, _MultiObjectiveTensorSpace
from opytimizer.math.aggregation import (
    PBI,
    ModifiedTchebycheff,
    Tchebycheff,
    WeightedSum,
    _BaseAggregation,
)
from opytimizer.utils import cuda, logging
from opytimizer.utils.operators import (
    PolynomialMutation,
    PolynomialMutationTensor,
    SBXCrossover,
    SBXCrossoverTensor,
)

logger = logging.get_logger(__name__)

# Aggregation functions that are available inside the CUDA kernels
_CUDA_AGGREGATIONS = {WeightedSum: 0, Tchebycheff: 1, ModifiedTchebycheff: 2, PBI: 3}

_MOEAD_KERNELS_SRC = cuda.PHILOX_SRC + cuda.VARIATION_SRC + r"""
#define GENES 4

__device__ inline REAL uniform(unsigned int word) {
    return sizeof(REAL) == 8
        ? (REAL) (word * 2.3283064365386963e-10)
        : (REAL) (word >> 8) * (REAL) 5.9604644775390625e-8;
}

__device__ inline unsigned int below(unsigned int word, unsigned int n) {
    return __umulhi(word, n);
}

// Mating selection, SBX with a single child and polynomial mutation. Each thread
// creates GENES consecutive genes of an offspring.
extern "C" __global__ void create_offspring(
    const REAL* __restrict__ X, REAL* __restrict__ O, const int* __restrict__ T,
    const REAL* __restrict__ lb, const REAL* __restrict__ ub,
    const unsigned int* __restrict__ key, unsigned int generation,
    REAL sbx_eta, unsigned long long sbx_rate, unsigned long long gene_rate,
    REAL mutation_eta, unsigned long long mutation_rate,
    int n_offspring, int n_neighbors, int n_variables, int n_dimensions
) {
    const int size = n_variables * n_dimensions;
    const int n_groups = (size + GENES - 1) / GENES;
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long) n_offspring * n_groups) return;
    const int i = (int) (tid / n_groups);
    const int start = (int) (tid % n_groups) * GENES;

    // Two different neighbors, shared by all genes of the offspring
    unsigned int c[4] = {(unsigned int) i, 0u, generation, 1u};
    philox(c, key[0], key[1]);
    const int first = below(c[0], n_neighbors);
    const int second = n_neighbors > 1
        ? (first + 1 + below(c[1], n_neighbors - 1)) % n_neighbors : first;
    const REAL* x1 = X + (long long) T[(long long) i * n_neighbors + first] * size;
    const REAL* x2 = X + (long long) T[(long long) i * n_neighbors + second] * size;
    const bool crossover = c[2] < sbx_rate;
    REAL* child = O + (long long) i * size;

    for (int g = start; g < start + GENES && g < size; g++) {
        unsigned int w[4] = {(unsigned int) i, (unsigned int) g, generation, 0u};
        philox(w, key[0], key[1]);

        const int v = g / n_dimensions;
        const REAL low = lb[v], high = ub[v], a = x1[g], b = x2[g];
        REAL x = a;
        if (low != high) {
            if (crossover && w[0] < gene_rate && fabs(a - b) > (REAL) 1e-14)
                x = sbx_child<REAL>(
                    a, b, low, high, sbx_eta, uniform(w[1]), w[0] < gene_rate / 2
                );
            if (w[2] < mutation_rate)
                x = polynomial_mutation<REAL>(
                    x, low, high, mutation_eta, uniform(w[3])
                );
        }
        child[g] = x;
    }
}

__device__ inline REAL aggregate(
    const REAL* f, const REAL* w, const REAL* z, int n_objectives, REAL theta
) {
#if AGGREGATION == 0
    REAL total = 0;
    for (int m = 0; m < n_objectives; m++) total += w[m] * f[m];
    return total;
#elif AGGREGATION == 3
    REAL norm = 0, d1 = 0, d2 = 0;
    for (int m = 0; m < n_objectives; m++) {
        norm += w[m] * w[m];
        d1 += (f[m] - z[m]) * w[m];
    }
    norm = norm == 0 ? (REAL) 1e-10 : sqrt(norm);
    d1 /= norm;
    for (int m = 0; m < n_objectives; m++) {
        const REAL d = f[m] - z[m] - d1 * (w[m] / norm);
        d2 += d * d;
    }
    return d1 + theta * sqrt(d2);
#else
    REAL largest = 0;
    for (int m = 0; m < n_objectives; m++) {
        const REAL diff = fabs(f[m] - z[m]);
#if AGGREGATION == 1
        const REAL value = w[m] * diff;
#else
        const REAL value = diff / (w[m] > (REAL) 1e-6 ? w[m] : (REAL) 1e-6);
#endif
        if (value > largest || value != value) largest = value;
    }
    return largest;
#endif
}

// Each thread finds the best offspring that challenges a subproblem, whose index is
// written to `winners` (-1 if the current solution is kept), and replaces its fitness.
extern "C" __global__ void select_offspring(
    REAL* __restrict__ F, const REAL* __restrict__ F_new, const REAL* __restrict__ W,
    const REAL* __restrict__ z, const int* __restrict__ offsets,
    const int* __restrict__ challengers, int* __restrict__ winners, REAL theta,
    int n_targets, int n_objectives
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_targets) return;
    REAL* f = F + (long long) j * n_objectives;
    const REAL* w = W + (long long) j * n_objectives;

    int winner = -1;
    REAL best = aggregate(f, w, z, n_objectives, theta);
    for (int k = offsets[j]; k < offsets[j + 1]; k++) {
        const REAL* f_new = F_new + (long long) challengers[k] * n_objectives;
        const REAL value = aggregate(f_new, w, z, n_objectives, theta);
        if (value < best || (winner < 0 && value == best)) {
            best = value;
            winner = challengers[k];
        }
    }

    winners[j] = winner;
    if (winner >= 0)
        for (int m = 0; m < n_objectives; m++)
            f[m] = F_new[(long long) winner * n_objectives + m];
}

extern "C" __global__ void copy_offspring(
    REAL* __restrict__ X, const REAL* __restrict__ O, const int* __restrict__ winners,
    int n_targets, int size
) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long) n_targets * size) return;
    const int winner = winners[tid / size];
    if (winner >= 0) X[tid] = O[(long long) winner * size + tid % size];
}
"""


class MOEAD(MultiObjectiveOptimizer):
    """MOEAD class, inherited from Optimizer.

    References:
        Zhang, Q., & Li, H. (2007). MOEA/D: A multiobjective evolutionary algorithm based on decomposition.
        IEEE Transactions on evolutionary computation, 11(6), 712-731.

    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        crossover_operator=None,
        mutation_operator=None,
        weight_vectors=None,
        neighborhood_size: int = None,
        decomposition_method: _BaseAggregation = None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Crossover operator to be used.
            mutation_operator: Mutation operator to be used.
            weight_vectors: Weights generated by utils.weight_vectors methods
            neighborhood_size: The size of agent's neighborhood.
            decomposition_method: The decomposition method reference (avaliable methods on `utils.math.aggregation`)


        """
        logger.info("Overriding class: Optimizer -> MOEAD (Default).")

        super().__init__()

        self.neighborhood_size = neighborhood_size
        self.crossover_operator = crossover_operator or SBXCrossover(n_offspring=1)
        self.mutation_operator = mutation_operator or PolynomialMutation()
        self.decomposition_method = decomposition_method or Tchebycheff()
        self.weight_vectors = weight_vectors

        self.build(params)

        self.T = None  # neighborhood index array

        logger.info("Class overrided.")

    @property
    def neighborhood_size(self) -> int:
        """Size of neighborhood T."""
        return self._neighborhood_size

    @neighborhood_size.setter
    def neighborhood_size(self, neighborhood_size: Optional[int]) -> None:
        if neighborhood_size is not None:
            if not isinstance(neighborhood_size, int):
                raise e.TypeError("`neighborhood_size` should be an integer.")
            if neighborhood_size < 2:
                raise e.ValueError("`neighborhood_size` should be higher than 1.")

        self._neighborhood_size = neighborhood_size

    @property
    def T(self) -> np.ndarray:
        """Neighborhood of each subproblem."""
        return self._T

    @T.setter
    def T(self, T: np.ndarray) -> None:
        self._T = T

    @property
    def weight_vectors(self) -> np.ndarray:
        """Normalized weights vector."""
        return self._weight_vectors

    @weight_vectors.setter
    def weight_vectors(self, weights: np.ndarray) -> None:
        if not isinstance(weights, np.ndarray):
            weights = np.array(weights)
        self._weight_vectors = weights

    @property
    def z(self) -> np.ndarray:
        """Reference point."""
        return self._z

    @z.setter
    def z(self, ref: np.ndarray) -> None:
        if not isinstance(ref, np.ndarray):
            ref = np.array(ref)
        self._z = ref

    def _build_neighborhood(self) -> None:
        dists = (
            np.sum(self.weight_vectors**2, axis=1, keepdims=True)
            - 2 * np.dot(self.weight_vectors, self.weight_vectors.T)
            + np.sum(self.weight_vectors**2, axis=1)
        )
        dists = np.maximum(dists, 0)
        neighbors = np.argpartition(dists, kth=self.neighborhood_size, axis=1)[
            :, : self.neighborhood_size
        ]

        rows = np.arange(neighbors.shape[0])[:, None]
        sorted_neighbors = neighbors[rows, np.argsort(dists[rows, neighbors], axis=1)]

        self.T = sorted_neighbors

    def _parents_indices_selection(self, subproblem_index: int) -> Tuple[int, int]:
        """Returns the parents indices"""

        parents_indices = np.random.choice(self.T[subproblem_index], 2, replace=False)
        return parents_indices[0], parents_indices[1]

    def _genetic_operators(self, P1: Agent, P2: Agent) -> Union[Agent, List[Agent]]:

        offspring = self.crossover_operator(P1, P2)

        if isinstance(offspring, tuple):
            # two offsprings
            child_1, child_2 = offspring
            child_1, child_2 = self.mutation_operator(
                child_1[0]
            ), self.mutation_operator(child_2[0])
            return [child_1, child_2]
        else:
            # one offspring
            child_1 = self.mutation_operator(offspring)
            return child_1

    def _environmental_selection(
        self, children: List[Agent], subproblem_index: int, space: _MultiObjectiveSpace
    ) -> None:

        neighbors = self.T[subproblem_index]

        weights = self.weight_vectors[neighbors]
        neighbors_fit = np.array([space.agents[idx].fit for idx in neighbors])

        current_pop_aggr = self.decomposition_method(
            neighbors_fit, weights, np, z=self.z
        )

        children_aggr = np.array(
            [
                self.decomposition_method(child.fit, weights, np, z=self.z)
                for child in children
            ]
        )

        best_child_indices = np.argmin(children_aggr, axis=0)
        best_child_aggr = np.min(children_aggr, axis=0)

        replace_mask = best_child_aggr <= current_pop_aggr

        for i, neighbor_index in enumerate(neighbors):
            if replace_mask[i]:
                selected_agent = children[best_child_indices[i]]
                space.agents[neighbor_index].position = selected_agent.position.copy()
                space.agents[neighbor_index].fit = selected_agent.fit.copy()

    def compile(self, space: _MultiObjectiveSpace):

        if self.neighborhood_size is None:
            self.neighborhood_size = int(0.2 * space.n_agents)

        self._build_neighborhood()

        self.z = np.full(shape=space.n_objectives, fill_value=np.inf)

    def evaluate(self, space: _MultiObjectiveSpace, function: Function) -> None:

        # Initial evaluation -> then this function will be overrided
        for agent in space.agents:
            agent.fit = function(agent.position)
            self.z = np.minimum(self.z, agent.fit)

        self.evaluate = lambda: None

    def update(self, space: _MultiObjectiveSpace, function: Function) -> None:
        # main loop

        # subproblems permutation -> avoids update bias
        subproblems_order = np.random.permutation(space.n_agents)

        for sub_problem_index in subproblems_order:
            p_1_index, p_2_index = self._parents_indices_selection(sub_problem_index)
            children = self._genetic_operators(
                space.agents[p_1_index], space.agents[p_2_index]
            )

            fits = []
            for child in children:
                child.fit = function(child.position)
                fits.append(child.fit)

            self.z = np.minimum(self.z, np.min(fits, axis=0))

            self._environmental_selection(children, sub_problem_index, space)


# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


class MOEADTensor(MultiObjectiveOptimizer, TensorizedMultiObjectiveOptimizer):
    """
    Tensorized implementation of MOEA/D
    based on the following work:
    Z. Liang, H. Li, N. Yu, K. Sun and R. Cheng, "Bridging Evolutionary Multiobjective Optimization and GPU Acceleration via Tensorization,"
    in IEEE Transactions on Evolutionary Computation, vol. 30, no. 1, pp. 420-434, Feb. 2026, doi: 10.1109/TEVC.2025.3555605.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        crossover_operator=None,
        mutation_operator=None,
        weight_vectors=None,
        decomposition_method: _BaseAggregation = None,
        neighborhood_size: int = None,
    ) -> None:
        """Initialization method."""
        logger.info("Overriding class: Optimizer -> MOEAD (Tensor).")

        super().__init__()

        self.n_subproblems = None
        self.neighborhood_size = None
        self.crossover_operator = crossover_operator or SBXCrossoverTensor(
            env=Environment("numpy", "float32")
        )
        self.mutation_operator = mutation_operator or PolynomialMutationTensor(
            env=Environment("numpy", "float32")
        )
        self.decomposition_method = decomposition_method or PBI()
        self.weight_vectors = weight_vectors
        self.neighborhood_size = neighborhood_size

        # Populated in `compile` (constants of the run, computed once).
        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy
        self._targets = None  # (n_subproblems * T,) population index of each pair
        self._src = None  # (n_subproblems * T,) offspring index of each pair
        self._W_nb = None  # (n_subproblems * T, M) weights of each pair's target
        self._W_targets = None  # (n_targets, M) weights of each target
        self._pairs = None  # (n_targets, max. challengers) pairs of each target
        self._is_pair = None  # False in the padding of `_pairs`
        self._T_mod = None  # (n_subproblems, T) neighborhood, wrapped to n_agents
        self._rows = None  # (n_subproblems,) row indices for mating selection

        self.build(params)

        logger.info("Class overrided.")

    @property
    def n_subproblems(self) -> int:
        return self._n_subproblems

    @n_subproblems.setter
    def n_subproblems(self, n_subproblems: Optional[int]) -> None:
        if n_subproblems is not None:
            if not isinstance(n_subproblems, int):
                raise TypeError("`n_subproblems` should be an integer.")
            if n_subproblems <= 0:
                raise ValueError("`n_subproblems` should be higher than 0.")
        self._n_subproblems = n_subproblems

    @property
    def neighborhood_size(self) -> int:
        return self._neighborhood_size

    @neighborhood_size.setter
    def neighborhood_size(self, neighborhood_size: Optional[int]) -> None:
        if neighborhood_size is not None:
            if not isinstance(neighborhood_size, int):
                raise TypeError("`neighborhood_size` should be an integer.")
            if neighborhood_size < 2:
                raise ValueError("`neighborhood_size` should be higher than 1.")
        self._neighborhood_size = neighborhood_size

    @property
    def T(self) -> Any:
        return self._T

    @T.setter
    def T(self, T: Any) -> None:
        self._T = T

    @property
    def weight_vectors(self) -> Any:
        return self._weight_vectors

    @weight_vectors.setter
    def weight_vectors(self, weights: Any) -> None:
        self._weight_vectors = weights

    @property
    def z(self) -> Any:
        return self._z

    @z.setter
    def z(self, ref: Any) -> None:
        self._z = ref

    def compile(self, space: _MultiObjectiveTensorSpace, **kwargs) -> None:
        """Compiles additional information that is used by this optimizer."""
        # Concrete module, resolved once.
        xp = space.env.xp.__wrapped__
        dtype = space.env.dtype
        self._xp = xp

        if self.n_subproblems is None:
            self.n_subproblems = space.n_agents

        if self.neighborhood_size is None:
            self.neighborhood_size = max(2, int(xp.ceil(self.n_subproblems * 0.2)))

        self.weight_vectors = xp.asarray(self.weight_vectors)
        self.crossover_operator.env = space.env
        self.mutation_operator.env = space.env

        # A single child is used per subproblem. 
        if isinstance(self.crossover_operator, SBXCrossoverTensor):
            self.crossover_operator = copy.copy(self.crossover_operator)
            self.crossover_operator.n_offspring = 1

        self._build_neighborhood(xp)

        self.weight_vectors = self.weight_vectors.astype(dtype)
        self.z = xp.full(space.n_objectives, xp.inf, dtype=dtype)

        #Run constants of the replacement step
        n_agents = space.n_agents
        n_neighbors = self.T.shape[1]
        self._T_mod = self.T % n_agents
        self._rows = xp.arange(self.n_subproblems)
        # Row-major flattening of `T`: pair k = (subproblem k // T, neighbor k % T).
        self._targets = self.T.reshape(-1) % n_agents
        self._src = xp.repeat(xp.arange(self.n_subproblems), n_neighbors)
        self._W_nb = self.weight_vectors[self._targets]
        self._W_targets = self.weight_vectors[:n_agents]

        # Pairs grouped by target, whose rows are padded to the same length
        n_targets = self._W_targets.shape[0]
        order = xp.argsort(self._targets * self.n_subproblems + self._src)
        targets = self._targets[order]
        n_challengers = xp.bincount(targets, minlength=n_targets)
        position = xp.arange(len(order)) - xp.searchsorted(targets, targets)
        self._pairs = xp.zeros((n_targets, int(n_challengers.max())), dtype=xp.int64)
        self._pairs[targets, position] = order
        columns = xp.arange(self._pairs.shape[1])
        self._is_pair = columns < n_challengers[:, xp.newaxis]

    def _build_neighborhood(self, xp, max_elements: int = 1 << 24) -> None:
        # Blocks of rows, as the distances between all pairs may not fit in memory
        weights = self.weight_vectors
        chunk = max(1, max_elements // weights.shape[0])

        neighbors = []
        for start in range(0, weights.shape[0], chunk):
            block = weights[start : start + chunk]
            distances = xp.zeros((block.shape[0], weights.shape[0]), weights.dtype)
            for m in range(weights.shape[1]):
                distances += (block[:, m, xp.newaxis] - weights[xp.newaxis, :, m]) ** 2

            order = xp.argsort(distances, axis=1, kind="stable")
            neighbors.append(order[:, : self.neighborhood_size].copy())

        self.T = xp.concatenate(neighbors)

    def _compute_fit(
        self, space: _MultiObjectiveTensorSpace, function: Function, X: Any
    ) -> Any:
        """Evaluates the solutions `X` in the precision of the space."""
        fit = self._xp.asarray(function(X, xp=self._xp), dtype=space.env.dtype)

        expected_shape = (X.shape[0], space.n_objectives)
        if fit.shape != expected_shape:
            raise e.SizeError(
                f"The objective function should return the shape {expected_shape} "
                f"(n_agents, n_objectives), but it returned {fit.shape}"
            )

        return fit

    def evaluate(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        xp = self._xp

        space.F = self._compute_fit(space, function, space.X)

        self.z = xp.minimum(self.z, xp.min(space.F, axis=0))

        self.evaluate = lambda: None

    def _mating_selection(self, space: _MultiObjectiveTensorSpace) -> Tuple:
        """Selects two different neighbors of each subproblem."""
        xp = self._xp
        n_neighbors = self._T_mod.shape[1]

        # `randint` would synchronize the GPU with the host
        u = xp.random.random((2, self.n_subproblems))
        first = (u[0] * n_neighbors).astype(xp.int64)
        shift = (u[1] * (n_neighbors - 1)).astype(xp.int64)
        second = (first + 1 + shift) % n_neighbors

        parents1_X = space.X[self._T_mod[self._rows, first]]
        parents2_X = space.X[self._T_mod[self._rows, second]]

        return parents1_X, parents2_X

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates one offspring per subproblem."""
        parents1_X, parents2_X = self._mating_selection(space)

        offspring_X = self.crossover_operator(
            parents1_X, parents2_X, space.lb, space.ub
        )
        if isinstance(offspring_X, tuple):
            offspring_X = offspring_X[0]
        offspring_X = self.mutation_operator(offspring_X, space.lb, space.ub)

        return offspring_X[: self.n_subproblems].astype(space.X.dtype, copy=False)

    def _find_winners(self, space: _MultiObjectiveTensorSpace, F_new: Any) -> Any:
        """Finds the best offspring that challenges each target.

        Returns:
            (Any): Index of the offspring that replaces each target, or -1 when its
                current solution is kept.

        """
        xp = self._xp
        targets = self._targets
        n_targets = self._W_targets.shape[0]

        # targets[k]: population index being challenged by pair k
        # _src[k] : offspring index that challenges it
        # _W_nb[k] : weight vector of the target (constant -> cached)
        g_old = self.decomposition_method(
            space.F[:n_targets], self._W_targets, xp, z=self.z
        )
        g_new = self.decomposition_method(F_new[self._src], self._W_nb, xp, z=self.z)

        accepted = g_new <= g_old[targets]

        # Several offspring can claim the same target: keep the one with the best
        # (lowest) aggregated value.

        g_new = xp.where(accepted, g_new, xp.inf)
        best = xp.argmin(xp.where(self._is_pair, g_new[self._pairs], xp.inf), axis=1)

        rows = xp.arange(n_targets)
        best_pairs = self._pairs[rows, best]
        replaced = self._is_pair[rows, best] & accepted[best_pairs]

        return xp.where(replaced, self._src[best_pairs], -1)

    def _replace(
        self, space: _MultiObjectiveTensorSpace, X_new: Any, F_new: Any
    ) -> None:
        """Replaces the solutions that are not better than their challengers."""
        xp = self._xp
        winners = self._find_winners(space, F_new)

        if not space.env.use_cuda:
            replaced = xp.nonzero(winners >= 0)[0]
            space.X[replaced] = X_new[winners[replaced]]
            space.F[replaced] = F_new[winners[replaced]]
            return

        # Rewriting every row is cheaper than waiting for the number of replacements
        n_targets = winners.shape[0]
        replaced = (winners >= 0)[:, xp.newaxis]
        space.F[:n_targets] = xp.where(replaced, F_new[winners], space.F[:n_targets])
        replaced = replaced[:, :, xp.newaxis]
        space.X[:n_targets] = xp.where(replaced, X_new[winners], space.X[:n_targets])

    def update(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        xp = self._xp

        X_new = self._create_offspring(space)
        F_new = self._compute_fit(space, function, X_new)

        self.z = xp.minimum(self.z, xp.min(F_new, axis=0))

        self._replace(space, X_new, F_new)


class MOEADCuda(MOEADTensor):
    """
    MOEA/D with CuPy RawKernels.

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
        weight_vectors=None,
        decomposition_method: _BaseAggregation = None,
        neighborhood_size: int = None,
    ) -> None:
        """Initialization method."""

        super().__init__(
            params,
            crossover_operator,
            mutation_operator,
            weight_vectors,
            decomposition_method,
            neighborhood_size,
        )

        # Populated in `compile`
        self._real = None  # C type of the population
        self._key = None  # key of the random numbers, stored on the device
        self._generation = 0
        self._bounds = None  # (n_variables,) lower and upper bounds
        self._offspring = None  # buffer of the offspring
        self._neighbors = None  # `_T_mod`, as int32
        self._offsets = None  # (n_targets + 1,) first challenger of each target
        self._challengers = None  # (n_subproblems * T,) offspring index

    def compile(self, space: _MultiObjectiveTensorSpace, **kwargs) -> None:
        """Compiles additional information that is used by this optimizer."""
        if not space.env.use_cuda:
            raise e.ValueError("`MOEADCuda` requires a space with the `cupy` backend")
        self._real = cuda.real_type(space.env.dtype)

        super().compile(space, **kwargs)

        xp = self._xp
        dtype = space.X.dtype
        n_targets = self._W_targets.shape[0]

        self._bounds = tuple(
            xp.ascontiguousarray(xp.asarray(bound, dtype=dtype).reshape(-1))
            for bound in (space.lb, space.ub)
        )
        self._offspring = xp.empty(
            (self.n_subproblems,) + space.X.shape[1:], dtype=dtype
        )
        self._neighbors = xp.ascontiguousarray(self._T_mod.astype(np.int32))

        self._challengers = self._src[self._pairs[self._is_pair]].astype(np.int32)
        self._offsets = xp.zeros(n_targets + 1, dtype=np.int32)
        self._offsets[1:] = xp.cumsum(xp.sum(self._is_pair, axis=1))

        # Builds the kernels, which have no work to do
        self._key = xp.zeros(2, dtype=np.uint32)
        if self._has_cuda_variation():
            self._launch_variation(space, 0)
        winners = xp.empty(n_targets, dtype=np.int32)
        if type(self.decomposition_method) in _CUDA_AGGREGATIONS:
            self._launch_selection(space.F, space.F, winners, 0)
        self._launch_copy(space.X, space.X, winners, 0)

        # The key is drawn by the first update, so it depends on `cupy.random.seed`
        self._key = None
        self._generation = 0

    def _get_kernel(self, name: str, *options: str) -> Any:
        options = (f"-DREAL={self._real}", *(options or ("-DAGGREGATION=0",)))
        return cuda.get_kernel(self._xp, _MOEAD_KERNELS_SRC, name, options)

    def _has_cuda_variation(self) -> bool:
        return (
            type(self.crossover_operator) is SBXCrossoverTensor
            and type(self.mutation_operator) is PolynomialMutationTensor
        )

    def _launch_variation(
        self, space: _MultiObjectiveTensorSpace, n_offspring: int
    ) -> None:
        _, n_variables, n_dimensions = space.X.shape
        real = space.X.dtype.type
        crossover, mutation = self.crossover_operator, self.mutation_operator

        cuda.launch(
            self._get_kernel("create_offspring"),
            max(1, n_offspring * ((n_variables * n_dimensions + 3) // 4)),
            self._xp.ascontiguousarray(space.X),
            self._offspring,
            self._neighbors,
            *self._bounds,
            self._key,
            np.uint32(self._generation),
            real(crossover.eta),
            cuda.probability(crossover.rate),
            cuda.probability(crossover.gene_rate),
            real(mutation.eta),
            cuda.probability(mutation.rate),
            np.int32(n_offspring),
            np.int32(self._neighbors.shape[1]),
            np.int32(n_variables),
            np.int32(n_dimensions),
        )

    def _launch_selection(self, F: Any, F_new: Any, winners: Any, n: int) -> None:
        method = self.decomposition_method
        aggregation = _CUDA_AGGREGATIONS[type(method)]

        cuda.launch(
            self._get_kernel("select_offspring", f"-DAGGREGATION={aggregation}"),
            max(1, n),
            F,
            F_new,
            self._W_targets,
            self.z,
            self._offsets,
            self._challengers,
            winners,
            F.dtype.type(getattr(method, "theta", 0.0)),
            np.int32(n),
            np.int32(F.shape[1]),
        )

    def _launch_copy(self, X: Any, X_new: Any, winners: Any, n: int) -> None:
        size = X.shape[1] * X.shape[2]

        cuda.launch(
            self._get_kernel("copy_offspring"),
            max(1, n * size),
            X,
            X_new,
            winners,
            np.int32(n),
            np.int32(size),
        )

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates one offspring per subproblem."""
        if not self._has_cuda_variation():
            return super()._create_offspring(space)

        if self._key is None:
            self._key = cuda.random_key(self._xp)
        self._launch_variation(space, self.n_subproblems)
        self._generation += 1

        return self._offspring

    def _replace(
        self, space: _MultiObjectiveTensorSpace, X_new: Any, F_new: Any
    ) -> None:
        """Replaces the solutions that are not better than their challengers."""
        xp = self._xp
        if type(self.decomposition_method) not in _CUDA_AGGREGATIONS:
            super()._replace(space, X_new, F_new)
            return

        # The kernels write to the population, whose rows should be contiguous
        space.X = xp.ascontiguousarray(space.X)
        space.F = xp.ascontiguousarray(space.F)
        n_targets = self._W_targets.shape[0]
        winners = xp.empty(n_targets, dtype=np.int32)

        self._launch_selection(space.F, xp.ascontiguousarray(F_new), winners, n_targets)
        self._launch_copy(space.X, xp.ascontiguousarray(X_new), winners, n_targets)


# ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


class MOEAD_DE(MultiObjectiveOptimizer):
    """MOEA/D-DE class, inherited from Optimizer.

    References:
        Li, H., & Zhang, Q. (2008). Multiobjective optimization problems with complicated Pareto sets, MOEA/D and NSGA-II.
        IEEE transactions on evolutionary computation, 13(2), 284-302.

    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        CR: Union[float, int] = 1.0,
        nr: int = 2,
        F: Union[float, int] = 0.5,
        neighborhood_prob: float = 0.9,
        mutation_operator=None,
        weight_vectors=None,
        decomposition_function: _BaseAggregation = None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            mutation_operator: Mutation operator to be used.
            weight_vectors: Weights vector to be used.

        """
        logger.info("Overriding class: Optimizer -> MOEA/D-DE.")

        super().__init__()
        self.n_subproblems = None
        self.mutation_operator = mutation_operator or PolynomialMutation()
        self.weight_vectors = weight_vectors
        self.decomposition_function = decomposition_function or Tchebycheff()
        self.CR = CR
        self.F = F
        self.nr = nr
        self.neighborhood_prob = neighborhood_prob
        self.neighborhood_size = 20

        self.build(params)

        logger.info("Class overrided.")

    @property
    def CR(self) -> Union[float, int]:
        return self._CR

    @CR.setter
    def CR(self, rate: Union[float, int]) -> None:
        if not isinstance(rate, (float, int)):
            raise e.TypeError("`CR` should be an integer or float")

        if rate < 0.0 or rate > 1.0:
            raise e.ValueError("`CR` should be in [0, 1] interval")

        self._CR = rate

    @property
    def nr(self) -> int:
        """Maximun number of replacements in the mating pool"""
        return self._nr

    @nr.setter
    def nr(self, nr: int) -> None:
        if not isinstance(nr, int):
            raise e.TypeError("`nr` should be an integer.")
        if nr < 1:
            raise e.ValueError("`nr` should be greater equal than 1.")
        self._nr = nr

    @property
    def F(self) -> float:
        """The scalling factor"""
        return self._F

    @F.setter
    def F(self, F) -> None:
        if not isinstance(F, (float, int)):
            raise e.TypeError("`F` should be a float or an integer.")
        if F <= 0:
            raise e.ValueError("`F` should be greater than 0.")
        self._F = F

    @property
    def neighborhood_prob(self) -> Union[float, int]:
        return self._neighborhood_prob

    @neighborhood_prob.setter
    def neighborhood_prob(self, prob: Union[float, int]) -> None:
        if not isinstance(prob, (int, float)):
            raise e.TypeError("`neighborhood_prob` should be an integer or float")

        if prob < 0 or prob > 1:
            raise e.ValueError("`neighborhood_prob` should be in [0,1] interval")

        self._neighborhood_prob = prob

    @property
    def n_subproblems(self) -> int:
        """Number of subproblems."""
        return self._n_subproblems

    @n_subproblems.setter
    def n_subproblems(self, n_subproblems: Optional[int]) -> None:
        if n_subproblems is not None:
            if not isinstance(n_subproblems, int):
                raise e.TypeError("`n_subproblems` should be an integer.")
            if n_subproblems <= 0:
                raise e.ValueError("`n_subproblems` should be higher than 0.")

        self._n_subproblems = n_subproblems

    @property
    def neighborhood_size(self) -> Union[float, int]:
        """Size of neighborhood T."""
        return self._neighborhood_size

    @neighborhood_size.setter
    def neighborhood_size(self, neighborhood_size: Union[float, int]) -> None:
        if neighborhood_size is not None:
            if not isinstance(neighborhood_size, int):
                raise e.TypeError("`neighborhood_size` should be an integer.")
            if neighborhood_size < 2:
                raise e.ValueError("`neighborhood_size` should be at least 2 agents.")

        self._neighborhood_size = neighborhood_size

    @property
    def T(self) -> np.ndarray:
        """Neighborhood of each subproblem."""
        return self._T

    @T.setter
    def T(self, T: np.ndarray) -> None:
        if not isinstance(T, np.ndarray):
            raise e.TypeError("`T` should be a numpy array.")
        self._T = T

    @property
    def weight_vectors(self) -> np.ndarray:
        """Normalized weights vector."""
        return self._weight_vectors

    @weight_vectors.setter
    def weight_vectors(self, weights: np.ndarray) -> None:
        if not isinstance(weights, np.ndarray):
            weights = np.array(weights)
        self._weight_vectors = weights

    @property
    def z(self) -> np.ndarray:
        """Reference point."""
        return self._z

    @z.setter
    def z(self, ref: np.ndarray) -> None:
        if not isinstance(ref, np.ndarray):
            ref = np.array(ref)
        self._z = ref

    @property
    def decomposition_function(self):
        return self._decomposition_function

    @decomposition_function.setter
    def decomposition_function(self, decomposition_function) -> None:

        self._decomposition_function = decomposition_function

    def compile(self, space: _MultiObjectiveSpace, **kwargs) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        # If n_subproblems is not defined, use the number of agents
        if self.n_subproblems is None:
            self.n_subproblems = space.n_agents

        # Build neighborhood
        self._build_neighborhood()

        # Initialize reference point
        self.z = np.full(space.n_objectives, np.inf)

        # Initialize iteration counter
        self._aux_iteration = 0

    def _build_neighborhood(self) -> None:
        """Builds the neighborhood using Euclidean distance."""
        n = len(self.weight_vectors)
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                distances[i, j] = g.euclidean_distance(
                    self.weight_vectors[i], self.weight_vectors[j]
                )

        self.T = np.argsort(distances, axis=1)[:, : self.neighborhood_size]

    def _select_neighbors(self, mating_pool: np.ndarray) -> np.ndarray:
        """Selects neighbors for reproduction.

        Args:
            mating_pool: Current agent mating pool.
            space: Space containing the population.

        Returns:
            (np.ndarray): Selected neighbor indices.

        """

        # Ensure we have at least 2 neighbors
        if len(mating_pool) < 2:
            return np.array([mating_pool[0], mating_pool[0]])

        # Select 2 random different neighbors
        selected = np.random.choice(mating_pool, 2, replace=False)

        # Map the subproblem indices back to the agent indices
        return selected

    def _DE_operator(
        self,
        parent1: Agent,
        parent2: Agent,
        parent3: Agent,
    ) -> Agent:
        """Applies DE operator.
        Args:
            parent1: First parent.
            parent2: Second parent.
            parent3: Third parent
            space: Space containing boundary information

        Returns:
            np.ndarray: mutated solution position
        """

        # Shallow copy, as the position and the fitness are replaced by new arrays
        mutant = copy.copy(parent1)
        mutant.position = parent1.position + self.F * (
            parent2.position - parent3.position
        )

        mutation_mask = np.random.rand(mutant.n_variables, 1) < self.CR

        positions = np.where(mutation_mask, mutant.position, parent1.position)

        mutant.position = positions
        mutant.position = np.clip(
            mutant.position, mutant.lb.reshape(-1, 1), mutant.ub.reshape(-1, 1)
        )

        return mutant

    def _apply_operators(
        self,
        parent1: Agent,
        parent2: Agent,
        parent3: Agent,
    ) -> Agent:
        """Applies DE and genetic operator.

        Args:
            parent1: First parent.
            parent2: Second parent.
            parent3: Third parent
            space: Space containing boundary information.

        Returns:
            np.ndarray: The generated children position.

        """

        # Apply DE operator
        child = self._DE_operator(parent1=parent1, parent2=parent2, parent3=parent3)

        child = self.mutation_operator(child)

        return child

    def _update_neighborhood(
        self,
        new_agent: Agent,
        space: _MultiObjectiveSpace,
        mating_pool: np.ndarray,
    ) -> None:
        """Updates the population in the neighborhood.

        Args:
            new_agents: Newly generated agents.
            new_f_values: Fitness values of new agents.
            space: Space containing the population.
            mating_pool: Current agent mating pool.
        """

        # Each solution is visited at most once, so all comparisons can be made upfront
        weights = self.weight_vectors[mating_pool]
        fits = np.array([space.agents[i].fit for i in mating_pool])

        current = self.decomposition_function(fits, weights, np, z=self.z)
        new = self.decomposition_function(new_agent.fit[None], weights, np, z=self.z)
        is_better = new <= current

        c = 0
        remaining = list(range(len(mating_pool)))

        while c < self.nr and remaining:
            i = remaining.pop(np.random.randint(len(remaining)))

            if is_better[i]:
                agent = space.agents[mating_pool[i]]
                agent.position = new_agent.position.copy()
                agent.fit = new_agent.fit.copy()
                c += 1

    def _build_mating_pool(self, index) -> np.ndarray:
        """Build the mating of each agent"""
        """
        Args:
            index: current agent index.
        Returns:
            The agent mating pool
        """

        if np.random.rand() < self.neighborhood_prob:
            return self.T[index].copy()
        else:
            return np.array([i for i in range(self.n_subproblems)])

    def evaluate(self, space: _MultiObjectiveSpace, function: Function) -> None:
        """Evaluates the fitness of the agents.

        Args:
            space: Space containing agents and evaluation-related information.
            function: Function to evaluate the fitness of the agents.

        """
        # Initial evaluation (first iteration)
        if self._aux_iteration == 0:
            for agent in space.agents:
                agent.fit = function(agent.position).squeeze()
                self.z = np.minimum(self.z, agent.fit)

            self._aux_iteration = 1

    def update(self, space: _MultiObjectiveSpace, function: Function) -> None:
        """Updates the population using MOEA/D.

        Args:
            space: Space containing agents and update-related information.
            function: Function to evaluate the fitness of the agents.

        """
        # For each agent in the population
        for index, agent in enumerate(space.agents):

            # Build the mating pool
            mating_pool = self._build_mating_pool(index)

            # Select neighbors
            selected = self._select_neighbors(mating_pool)

            parent2, parent3 = space.agents[selected[0]], space.agents[selected[1]]

            # Apply DE and polynomial mutation

            offspring = self._apply_operators(agent, parent2, parent3)

            # Evaluate new agents
            offspring.fit = function(offspring.position)

            # Update reference point
            self.z = np.minimum(self.z, offspring.fit)

            # Update population in neighborhood
            self._update_neighborhood(offspring, space, mating_pool)


# ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


class MOEAD_CMAES(MOEAD_DE):
    """MOEA/D-CMAES class, inherited from MOEAD_DE.

    It keeps the framework of MOEA/D-DE (neighborhood, global or local update and
    limited replacement), but samples the offspring of each subproblem from its own
    CMA-ES. Every CMA-ES is updated with the best offspring of all subproblems, so
    only one evaluation per subproblem is spent in each generation.

    The initial position of each agent is the initial mean of its subproblem.

    References:
        T.-C. Wang, R.-T. Liaw, and C.-K. Ting. MOEA/D using covariance matrix adaptation
        evolution strategy for complex multi-objective optimization problems.
        IEEE Congress on Evolutionary Computation (2016).

        N. Hansen. The CMA evolution strategy: a comparing review.
        Towards a new evolutionary computation (2006).

    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        mu: int = 10,
        sigma: Union[float, int] = 0.3,
        nr: int = 2,
        neighborhood_prob: float = 0.9,
        weight_vectors=None,
        decomposition_function: _BaseAggregation = None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            mu: Number of offspring used to update each distribution.
            sigma: Initial step size, relative to the range of each variable.
            nr: Maximum number of solutions replaced by each offspring.
            neighborhood_prob: Probability of a local update.
            weight_vectors: Weights vector to be used, one per agent.
            decomposition_function: Decomposition function to be used.

        """
        logger.info("Overriding class: MOEAD_DE -> MOEAD_CMAES.")

        super().__init__(
            nr=nr,
            neighborhood_prob=neighborhood_prob,
            weight_vectors=weight_vectors,
            decomposition_function=decomposition_function or ModifiedTchebycheff(),
        )

        self.mu = mu
        self.sigma = sigma

        self.build(params)

        logger.info("Class overrided.")

    @property
    def mu(self) -> int:
        """Number of offspring used to update each distribution."""
        return self._mu

    @mu.setter
    def mu(self, mu: int) -> None:
        if not isinstance(mu, int):
            raise e.TypeError("`mu` should be an integer.")
        if mu < 2:
            raise e.ValueError("`mu` should be higher than 1.")
        self._mu = mu

    @property
    def sigma(self) -> Union[float, int]:
        """Initial step size, relative to the range of each variable."""
        return self._sigma

    @sigma.setter
    def sigma(self, sigma: Union[float, int]) -> None:
        if not isinstance(sigma, (float, int)):
            raise e.TypeError("`sigma` should be a float or integer.")
        if sigma <= 0:
            raise e.ValueError("`sigma` should be higher than 0.")
        self._sigma = sigma

    def compile(self, space: _MultiObjectiveSpace, **kwargs) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        n = space.n_agents

        if self.weight_vectors.shape != (n, space.n_objectives):
            raise e.SizeError(
                f"`weight_vectors` should have shape ({n}, {space.n_objectives})."
            )
        if self.mu > n:
            raise e.ValueError("`mu` should not be higher than the number of agents.")

        self.n_subproblems = n
        super().compile(space, **kwargs)

        # Distributions are kept in the unit box, one row per subproblem
        d = space.n_variables * space.n_dimensions
        self.lb = np.repeat(np.ravel(space.lb), space.n_dimensions)
        self.range = np.repeat(np.ravel(space.ub), space.n_dimensions) - self.lb

        # Recombination weights
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / np.sum(weights)
        self.mu_eff = 1 / np.sum(self.weights**2)

        self.chi_n = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d**2))

        # Step-size control parameters
        self.c_sigma = (self.mu_eff + 2) / (d + self.mu_eff + 5)
        self.d_sigma = (
            1 + 2 * max(np.sqrt((self.mu_eff - 1) / (d + 1)) - 1, 0) + self.c_sigma
        )

        # Covariance matrix adaptation parameters
        self.c_c = (4 + self.mu_eff / d) / (d + 4 + 2 * self.mu_eff / d)
        self.c_1 = 2 / ((d + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1 - self.c_1,
            2 * (self.mu_eff - 2 + 1 / self.mu_eff) / ((d + 2) ** 2 + self.mu_eff),
        )

        self.decomp_per_iter = max(int(1 / (self.c_1 + self.c_mu) / d / 10), 1)

        # State of the distributions
        self.generation = 0
        self.steps = np.full(n, float(self.sigma))
        self.p_sigma = np.zeros((n, d))
        self.p_c = np.zeros((n, d))
        self.C = np.tile(np.eye(d), (n, 1, 1))
        self.C_sqrt = self.C.copy()
        self.C_invsqrt = self.C.copy()

    def _sample(self) -> np.ndarray:
        """Samples one offspring from the distribution of each subproblem.

        Returns:
            (np.ndarray): Offspring in the unit box, with shape (N, d).

        """

        z = np.random.standard_normal(self.mean.shape)
        y = np.einsum("nij,nj->ni", self.C_sqrt, z)

        return np.clip(self.mean + self.steps[:, None] * y, 0.0, 1.0)

    def _decode(self, x: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """Maps a point of the unit box to the search space."""

        x = self.lb + x * self.range
        return np.clip(x, self.lb, self.lb + self.range).reshape(shape)

    def _update_neighborhood(
        self,
        new_agent: Agent,
        space: _MultiObjectiveSpace,
        mating_pool: np.ndarray,
    ) -> None:
        """Replaces up to `nr` solutions of the pool, visited in random order.

        Args:
            new_agent: Newly generated agent.
            space: Space containing the population.
            mating_pool: Indices of the subproblems that may be replaced.

        """

        pool = np.random.permutation(mating_pool)
        weights = self.weight_vectors[pool]
        fits = np.array([space.agents[i].fit for i in pool])

        current = self.decomposition_function(fits, weights, np, z=self.z)
        new = self.decomposition_function(new_agent.fit[None], weights, np, z=self.z)

        for i in pool[new <= current][: self.nr]:
            space.agents[i].position = new_agent.position.copy()
            space.agents[i].fit = new_agent.fit.copy()

    def _update_distributions(self, X: np.ndarray, F: np.ndarray) -> None:
        """Updates the distribution of each subproblem with its best offspring.

        Args:
            X: Offspring of all subproblems in the unit box, with shape (N, d).
            F: Objective values of the offspring, with shape (N, M).

        """

        self.generation += 1
        d = X.shape[1]

        # Ranks all offspring according to each subproblem
        fitness = np.stack(
            [
                self.decomposition_function(F, w, np, z=self.z)
                for w in self.weight_vectors
            ]
        )
        best = np.argsort(fitness, axis=1, kind="stable")[:, : self.mu]

        # Updates means
        y = (X[best] - self.mean[:, None]) / self.steps[:, None, None]
        y_w = np.einsum("m,nmd->nd", self.weights, y)
        self.mean = self.mean + self.steps[:, None] * y_w

        # Updates evolution paths
        self.p_sigma = (1 - self.c_sigma) * self.p_sigma + np.sqrt(
            self.c_sigma * (2 - self.c_sigma) * self.mu_eff
        ) * np.einsum("nij,nj->ni", self.C_invsqrt, y_w)

        norm = np.linalg.norm(self.p_sigma, axis=1)
        h_sigma = (
            norm / np.sqrt(1 - (1 - self.c_sigma) ** (2 * self.generation))
            < (1.4 + 2 / (d + 1)) * self.chi_n
        ).astype(float)

        self.p_c = (1 - self.c_c) * self.p_c + h_sigma[:, None] * np.sqrt(
            self.c_c * (2 - self.c_c) * self.mu_eff
        ) * y_w

        # Updates covariance matrices
        decay = (
            1
            - self.c_1
            - self.c_mu
            + self.c_1 * (1 - h_sigma) * self.c_c * (2 - self.c_c)
        )
        self.C = (
            decay[:, None, None] * self.C
            + self.c_1 * self.p_c[:, :, None] * self.p_c[:, None, :]
            + self.c_mu * np.matmul((y * self.weights[:, None]).transpose(0, 2, 1), y)
        )

        # Updates step sizes
        self.steps = self.steps * np.exp(
            np.minimum(1.0, self.c_sigma / self.d_sigma * (norm / self.chi_n - 1))
        )

        # Keeps the scale of each distribution only in its step size, which does not
        # change the distribution, and bounds it. Offspring of other subproblems can
        # be arbitrarily far from the mean and would otherwise make it diverge
        scale = np.sqrt(np.einsum("nii->n", self.C) / d)
        self.C = self.C / scale[:, None, None] ** 2
        self.C_sqrt = self.C_sqrt / scale[:, None, None]
        self.C_invsqrt = self.C_invsqrt * scale[:, None, None]
        self.p_c = self.p_c / scale[:, None]
        self.steps = np.clip(self.steps * scale, 1e-12, 1.0)

        # Matrix decomposition
        if self.generation % self.decomp_per_iter == 0:
            self.C = (self.C + self.C.transpose(0, 2, 1)) / 2
            eigvals, B = np.linalg.eigh(self.C)
            D = np.sqrt(np.maximum(eigvals, 1e-8))[:, None, :]

            self.C_sqrt = np.matmul(B * D, B.transpose(0, 2, 1))
            self.C_invsqrt = np.matmul(B / D, B.transpose(0, 2, 1))

    def evaluate(self, space: _MultiObjectiveSpace, function: Function) -> None:
        """Samples and evaluates the initial population.

        Args:
            space: Space containing agents and evaluation-related information.
            function: Function to evaluate the fitness of the agents.

        """

        if self._aux_iteration == 0:
            X = np.array([agent.position.ravel() for agent in space.agents])
            scale = np.where(self.range > 0, self.range, 1.0)
            self.mean = (X - self.lb) / scale

            for agent, x in zip(space.agents, self._sample()):
                agent.position = self._decode(x, agent.position.shape)

        super().evaluate(space, function)

    def update(self, space: _MultiObjectiveSpace, function: Function) -> None:
        """Updates the population using MOEA/D-CMAES.

        Args:
            space: Space containing agents and update-related information.
            function: Function to evaluate the fitness of the agents.

        """

        offspring = copy.deepcopy(space.agents[0])
        X = self._sample()
        F = np.empty((space.n_agents, space.n_objectives))

        for index, x in enumerate(X):
            offspring.position = self._decode(x, offspring.position.shape)
            offspring.fit = np.ravel(function(offspring.position))
            F[index] = offspring.fit

            # Update reference point
            self.z = np.minimum(self.z, offspring.fit)

            # Global or local update of the population
            self._update_neighborhood(offspring, space, self._build_mating_pool(index))

        self._update_distributions(X, F)


# ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


class MOEAD_OnePlusOneCMA(MultiObjectiveOptimizer):
    """(1+1)-MOEA/D-CMA class, inherited from MultiObjectiveOptimizer.

    Each subproblem is solved by its own (1+1)-CMA-ES, whose mean is the position of
    the corresponding agent. Subproblems collaborate by elitist injection: each mean
    may be replaced by the best offspring that belongs to its subproblem.

    References:
        C. Lu, Y. Liu, and Q. Zhang. MOEA/D-CMA made better with (1+1)-CMA-ES.
        IEEE Congress on Evolutionary Computation (2024).

        C. Igel, N. Hansen, and S. Roth. Covariance matrix adaptation for
        multi-objective optimization. Evolutionary Computation (2007).

        T. Suttorp, N. Hansen, and C. Igel. Efficient covariance matrix update for
        variable metric evolution strategies. Machine Learning (2009).

    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        penalty: Union[float, int] = 1e-6,
        weight_vectors=None,
        decomposition_function: _BaseAggregation = None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            penalty: Penalty coefficient for offspring sampled out of the bounds.
            weight_vectors: Weights vector to be used, one per agent.
            decomposition_function: Decomposition function to be used.

        """
        logger.info("Overriding class: Optimizer -> MOEAD_OnePlusOneCMA.")

        super().__init__()

        self.penalty = penalty
        self.weight_vectors = weight_vectors
        self.decomposition_function = decomposition_function or PBI()

        self.build(params)

        logger.info("Class overrided.")

    @property
    def penalty(self) -> Union[float, int]:
        """Penalty coefficient for offspring sampled out of the bounds."""
        return self._penalty

    @penalty.setter
    def penalty(self, penalty: Union[float, int]) -> None:
        if not isinstance(penalty, (float, int)):
            raise e.TypeError("`penalty` should be a float or integer.")
        if penalty < 0:
            raise e.ValueError("`penalty` should be >= 0.")
        self._penalty = penalty

    @property
    def weight_vectors(self) -> np.ndarray:
        """Normalized weights vector."""
        return self._weight_vectors

    @weight_vectors.setter
    def weight_vectors(self, weights: np.ndarray) -> None:
        self._weight_vectors = np.asarray(weights)

    def compile(self, space: _MultiObjectiveSpace, **kwargs) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A Space object containing meta-information.

        """
        n = space.n_agents

        if self.weight_vectors.shape != (n, space.n_objectives):
            raise e.SizeError(
                f"`weight_vectors` should have shape ({n}, {space.n_objectives})."
            )

        d = space.n_variables * space.n_dimensions
        self.lb = np.repeat(np.ravel(space.lb), space.n_dimensions)
        self.ub = np.repeat(np.ravel(space.ub), space.n_dimensions)

        # Learning rates and damping
        self.c_r = 1 / 12
        self.c_p = 2 / (d + 2)
        self.c_cov = 2 / (d**2 + 6)
        self.damping = 1 + d / 2

        # Target and threshold of the success rate
        self.r_target = 2 / 11
        self.r_threshold = 0.44

        # State of the solvers. Covariances are kept as factors, C = A @ A.T
        self.steps = np.full(n, np.max(self.ub - self.lb) / 2)
        self.r = np.full(n, self.r_threshold)
        self.p = np.zeros((n, d))
        self.A = np.tile(np.eye(d), (n, 1, 1))
        self.A_inv = self.A.copy()

        # Reference point
        self.z = np.full(space.n_objectives, np.inf)

        norm = np.linalg.norm(self.weight_vectors, axis=1, keepdims=True)
        self._directions = self.weight_vectors / norm

    def _aggregate(self, F: np.ndarray, subproblems: Any = slice(None)) -> np.ndarray:
        """Evaluates each row of `F` on the corresponding subproblem."""

        return self.decomposition_function(
            F, self.weight_vectors[subproblems], np, z=self.z
        )

    def _update_solvers(self, y: np.ndarray, success: np.ndarray) -> None:
        """Updates success rates, evolution paths, covariances and step sizes.

        Args:
            y: Sampled steps, (offspring - mean) / step size, with shape (N, d).
            success: Whether each offspring improved its own subproblem.

        """

        self.r = (1 - self.c_r) * self.r + self.c_r * success

        # The path is stalled when the success rate is high
        stalled = self.r[success] >= self.r_threshold
        decay = self.c_p * (2 - self.c_p)

        p = (1 - self.c_p) * self.p[success]
        p += np.where(stalled, 0.0, np.sqrt(decay))[:, None] * y[success]
        self.p[success] = p

        # C <- alpha * C + c_cov * p @ p.T, applied to the factor and its inverse
        alpha = 1 - self.c_cov + np.where(stalled, self.c_cov * decay, 0.0)
        A, A_inv = self.A[success], self.A_inv[success]

        v = np.einsum("nij,nj->ni", A_inv, p)
        norm = np.maximum(np.sum(v**2, axis=1), 1e-300)
        root = np.sqrt(1 + self.c_cov / alpha * norm)
        scale = np.sqrt(alpha)[:, None, None]

        Av = np.einsum("nij,nj->ni", A, v) * ((root - 1) / norm)[:, None]
        vA = np.einsum("ni,nij->nj", v, A_inv) * ((1 - 1 / root) / norm)[:, None]

        self.A[success] = scale * (A + Av[:, :, None] * v[:, None, :])
        self.A_inv[success] = (A_inv - v[:, :, None] * vA[:, None, :]) / scale

        self.steps = self.steps * np.exp(
            (self.r - self.r_target) / (1 - self.r_target) / self.damping
        )

    def _inject(
        self, means: np.ndarray, F: np.ndarray, X: np.ndarray, F_new: np.ndarray
    ) -> None:
        """Replaces, in place, each mean by the best offspring of its subproblem.

        Args:
            means: Means of the solvers, with shape (N, d).
            F: Objective values of the means, with shape (N, M).
            X: Repaired offspring, with shape (N, d).
            F_new: Objective values of the offspring, with shape (N, M).

        """

        # Each offspring belongs to the subproblem with the closest direction
        owners = np.argmax((F_new - self.z) @ self._directions.T, axis=1)
        fitness = self._aggregate(F_new, owners)

        order = np.lexsort((fitness, owners))
        subproblems, first = np.unique(owners[order], return_index=True)
        best = order[first]

        is_better = fitness[best] < self._aggregate(F[subproblems], subproblems)
        means[subproblems[is_better]] = X[best[is_better]]
        F[subproblems[is_better]] = F_new[best[is_better]]

    def update(self, space: _MultiObjectiveSpace, function: Function) -> None:
        """Updates the population using (1+1)-MOEA/D-CMA.

        Args:
            space: Space containing agents and update-related information.
            function: Function to evaluate the fitness of the agents.

        """

        shape = space.agents[0].position.shape
        means = np.array(
            [agent.position.ravel() for agent in space.agents], dtype=float
        )
        F = np.array([np.ravel(agent.fit) for agent in space.agents], dtype=float)

        # Samples, repairs and evaluates one offspring per subproblem
        y = np.einsum("nij,nj->ni", self.A, np.random.standard_normal(means.shape))
        samples = means + self.steps[:, None] * y
        X = np.clip(samples, self.lb, self.ub)
        F_new = np.array([np.ravel(function(x.reshape(shape))) for x in X])

        self.z = np.min([self.z, F.min(axis=0), F_new.min(axis=0)], axis=0)

        # Model update, where offspring out of the bounds are penalized
        violation = np.sum((samples - X) ** 2, axis=1)
        fitness = self._aggregate(F_new) + self.penalty * violation
        success = fitness < self._aggregate(F)

        self._update_solvers(y, success)
        means[success], F[success] = X[success], F_new[success]

        self._inject(means, F, X, F_new)

        for agent, mean, fit in zip(space.agents, means, F):
            agent.position = mean.reshape(shape)
            agent.fit = fit

        self._mark_evaluated(space, function)
