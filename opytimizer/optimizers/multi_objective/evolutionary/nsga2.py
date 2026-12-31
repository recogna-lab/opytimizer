"""NSGA-II."""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Tuple

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import (
    Environment,
    MultiObjectiveOptimizer,
    TensorizedMultiObjectiveOptimizer,
)
from opytimizer.core.agent import Agent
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

# Front of the solutions that are not ranked, which do not survive
_UNRANKED = np.iinfo(np.int32).max

# Largest number of solutions that `NSGA2Cuda` compares in pairs, instead of sorting
# them, to find their crowding distances and the survivors
_PAIRWISE_LIMIT = 1 << 12

# The dominance relation takes a single bit per pair of solutions.
_DOMINANCE_SRC = r"""
#define UNRANKED 0x7FFFFFFF

// Bit b tells if the solution 32 * w + b dominates the solution j
template <typename T>
__device__ inline unsigned int dominance_word(const T* F, int n, int j, int w) {
    T f[N_OBJ];
    for (int m = 0; m < N_OBJ; m++) f[m] = F[(long long) j * N_OBJ + m];

    unsigned int word = 0;
    const int size = min(32, n - 32 * w);
    for (int b = 0; b < size; b++) {
        const T* a = F + (long long) (32 * w + b) * N_OBJ;
        bool no_worse = true, better = false;
        for (int m = 0; m < N_OBJ; m++) {
            const T value = a[m];
            no_worse &= value <= f[m];
            better |= value < f[m];
        }
        word |= (unsigned int) (no_worse && better) << b;
    }
    return word;
}

// First word, from `start`, with a dominator of j that is still active. A solution is
// never activated again, so the words before the last one that was found are skipped.
__device__ inline int find_dominator(
    const unsigned int* dominators, const unsigned int* active, int n, int j, int start
) {
    const int n_words = (n + 31) / 32;
    const unsigned int* words = dominators + (long long) j * n_words;
    int w = start;
    while (w < n_words && !(words[w] & active[w])) w++;
    return w;
}
"""


@functools.lru_cache(maxsize=None)
def _get_fused_kernel(xp: Any, name: str, n_objectives: int) -> Any:
    """Returns (and memoizes, per array module) a fused kernel of `NSGA2Tensor`."""
    in_params, out_params, operation = {
        "dominators": (
            "raw T F, int32 n",
            "raw uint32 words",
            """
            const int j = i % n, w = i / n;
            words[(long long) j * ((n + 31) / 32) + w] = dominance_word<T>(&F[0], n, j, w);
            """,
        ),
        "front": (
            "int32 old_rank, int32 old_start, raw uint32 dominators, "
            "raw uint32 active, int32 n, int32 front",
            "int32 rank, int32 start",
            """
            rank = old_rank;
            start = old_start;
            if (rank == UNRANKED) {
                start = find_dominator(&dominators[0], &active[0], n, i, start);
                if (start == (n + 31) / 32) rank = front;
            }
            """,
        ),
        "active": (
            "raw int32 ranks, int32 n",
            "uint32 word",
            """
            word = 0;
            for (int b = 0; b < 32 && 32 * i + b < n; b++)
                word |= (unsigned int) (ranks[32 * i + b] == UNRANKED) << b;
            """,
        ),
        "tournament": (
            "float64 u, float64 v, raw int32 ranks, raw T crowding, int32 n",
            "int64 winner",
            """
            const int first = (int) (u * n);
            const int second = (first + 1 + (int) (v * (n - 1))) % n;
            const bool wins = ranks[first] < ranks[second]
                || (ranks[first] == ranks[second]
                    && crowding[first] > crowding[second]);
            winner = wins ? first : second;
            """,
        ),
        "gap": (
            "int32 segment, raw int32 segments, raw T values, int32 size",
            "T gap",
            """
            // Binary searches for the limits of the segment
            int first = 0, last = i, after = size;
            while (first < last) {
                const int middle = (first + last) / 2;
                if (segments[middle] < segment) first = middle + 1;
                else last = middle;
            }
            last = i + 1;
            while (last < after) {
                const int middle = last + (after - last) / 2;
                if (segments[middle] > segment) after = middle;
                else last = middle + 1;
            }
            last--;

            if (i == first || i == last) {
                gap = (T) __longlong_as_double(0x7FF0000000000000LL);
            } else {
                const T scale = values[last] - values[first];
                gap = (values[i + 1] - values[i - 1]) / (scale == 0 ? (T) 1e-9 : scale);
                if (gap != gap) gap = 0;
            }
            """,
        ),
    }[name]

    return xp.ElementwiseKernel(
        in_params,
        out_params,
        operation,
        name=f"opytimizer_nsga2_{name}",
        preamble=f"#define N_OBJ {n_objectives}\n" + _DOMINANCE_SRC,
    )


# The parents are the winners of two binary tournaments. The rank of each agent is
# followed by the bits of its crowding distance
_MATING_SRC = r"""
__device__ inline int tournament(
    const unsigned int words[2], const int* mating, int n_agents
) {
    int i, j;
    distinct_pair(words, n_agents, &i, &j);
    const bool wins = mating[i] < mating[j]
        || (mating[i] == mating[j] && mating[n_agents + i] > mating[n_agents + j]);
    return wins ? i : j;
}

__device__ inline void select_parents(
    int pair, const unsigned int words[4], const int* mating, int n_agents,
    int* first, int* second
) {
    *first = tournament(words, mating, n_agents);
    *second = tournament(words + 2, mating, n_agents);
}
"""

# Each block of `compute_crowding` and `find_survivors` handles 32 solutions, one per
# thread of a warp, and each warp compares them with a slice of the population
_NSGA2_KERNELS_SRC = (
    _DOMINANCE_SRC
    + r"""
#define N_WARPS (BLOCK_SIZE / 32)

extern "C" __global__ void find_dominators(
    const REAL* __restrict__ F, unsigned int* __restrict__ dominators, int n
) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long) n * ((n + 31) / 32)) return;
    const int j = tid % n, w = tid / n;
    dominators[(long long) j * ((n + 31) / 32) + w] = dominance_word<REAL>(F, n, j, w);
}

// Ranks the solutions whose dominators are all in the previous fronts, and counts the
// solutions that are already ranked
extern "C" __global__ void find_front(
    const unsigned int* __restrict__ dominators,
    const unsigned int* __restrict__ active, unsigned int* __restrict__ new_active,
    int* __restrict__ ranks, int* __restrict__ starts, int* n_ranked, int n, int front
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool exists = j < n;
    bool ranked = exists && ranks[j] != UNRANKED;
    if (exists && !ranked) {
        starts[j] = find_dominator(dominators, active, n, j, starts[j]);
        ranked = starts[j] == (n + 31) / 32;
        if (ranked) ranks[j] = front;
    }

    const unsigned int word = __ballot_sync(0xFFFFFFFFu, exists && !ranked);
    if (exists && j % 32 == 0) new_active[j / 32] = word;
    const int count = __syncthreads_count(exists && ranked);
    if (threadIdx.x == 0) atomicAdd(n_ranked, count);
}

// The neighbors of a solution in its front are found without sorting it. Ties are
// broken by the index.
extern "C" __global__ void compute_crowding(
    const REAL* __restrict__ F, const int* __restrict__ ranks,
    REAL* __restrict__ crowding, int n, int n_fronts
) {
    __shared__ REAL extremes[4][BLOCK_SIZE];
    __shared__ bool neighbors[2][BLOCK_SIZE];

    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int j = blockIdx.x * 32 + lane;
    const bool exists = j < n;
    const int rank = exists ? ranks[j] : UNRANKED;
    const bool needed = rank < n_fronts;

    REAL f[N_OBJ], previous[N_OBJ], next[N_OBJ], lowest[N_OBJ], highest[N_OBJ];
    bool has_previous[N_OBJ], has_next[N_OBJ];
    for (int m = 0; m < N_OBJ; m++) {
        f[m] = needed ? F[(long long) j * N_OBJ + m] : 0;
        previous[m] = next[m] = lowest[m] = highest[m] = f[m];
        has_previous[m] = has_next[m] = false;
    }

    const int end = needed ? (long long) n * (warp + 1) / N_WARPS : 0;
    for (int i = (long long) n * warp / N_WARPS; i < end; i++) {
        if (ranks[i] != rank || i == j) continue;
        for (int m = 0; m < N_OBJ; m++) {
            const REAL value = F[(long long) i * N_OBJ + m];
            if (value < f[m] || (value == f[m] && i < j)) {
                if (!has_previous[m] || value > previous[m]) previous[m] = value;
                if (value < lowest[m]) lowest[m] = value;
                has_previous[m] = true;
            } else {
                if (!has_next[m] || value < next[m]) next[m] = value;
                if (value > highest[m]) highest[m] = value;
                has_next[m] = true;
            }
        }
    }

    REAL total = 0;
    bool boundary = false;
    for (int m = 0; m < N_OBJ; m++) {
        extremes[0][t] = previous[m];
        extremes[1][t] = next[m];
        extremes[2][t] = lowest[m];
        extremes[3][t] = highest[m];
        neighbors[0][t] = has_previous[m];
        neighbors[1][t] = has_next[m];
        __syncthreads();

        // The first warp merges the slices
        if (warp == 0 && needed) {
            for (int k = lane + 32; k < BLOCK_SIZE; k += 32) {
                if (neighbors[0][k]) {
                    if (!has_previous[m] || extremes[0][k] > previous[m])
                        previous[m] = extremes[0][k];
                    if (extremes[2][k] < lowest[m]) lowest[m] = extremes[2][k];
                    has_previous[m] = true;
                }
                if (neighbors[1][k]) {
                    if (!has_next[m] || extremes[1][k] < next[m])
                        next[m] = extremes[1][k];
                    if (extremes[3][k] > highest[m]) highest[m] = extremes[3][k];
                    has_next[m] = true;
                }
            }
            boundary |= !has_previous[m] || !has_next[m];
            const REAL range = highest[m] - lowest[m];
            const REAL gap = (next[m] - previous[m])
                / (range == 0 ? (REAL) 1e-9 : range);
            // The gap between infinite values is undefined
            if (gap == gap) total += gap;
        }
        __syncthreads();
    }

    if (warp == 0 && exists)
        crowding[j] = needed && boundary
            ? (REAL) __longlong_as_double(0x7FF0000000000000LL) : total;
}

// Finds the position of each solution when they are sorted by rank and, inside a front,
// by decreasing crowding distance
extern "C" __global__ void find_survivors(
    const int* __restrict__ ranks, const REAL* __restrict__ crowding,
    int* __restrict__ rows, int* __restrict__ new_ranks,
    REAL* __restrict__ new_crowding, int* __restrict__ mating,
    int n, int n_agents, int n_fronts
) {
    __shared__ int counts[BLOCK_SIZE];

    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int j = blockIdx.x * 32 + lane;
    const int rank = j < n ? ranks[j] : UNRANKED;
    const bool needed = rank < n_fronts;
    const REAL distance = needed ? crowding[j] : 0;

    int position = 0;
    const int end = needed ? (long long) n * (warp + 1) / N_WARPS : 0;
    for (int i = (long long) n * warp / N_WARPS; i < end; i++) {
        const int other = ranks[i];
        const REAL value = crowding[i];
        position += other < rank || (other == rank
            && (value > distance || (value == distance && i < j)));
    }
    counts[t] = position;
    __syncthreads();
    if (warp != 0 || !needed) return;

    for (int k = lane + 32; k < BLOCK_SIZE; k += 32) position += counts[k];
    if (position >= n_agents) return;

    rows[position] = j;
    new_ranks[position] = mating[position] = rank;
    new_crowding[position] = distance;
    mating[n_agents + position] = __float_as_int((float) distance);
}
"""
)


class NSGA2(MultiObjectiveOptimizer):
    """NSGA2 class, inherited from MultiObjectiveOptimizer.

    References:
        K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan, "A fast and elitist
        multiobjective genetic algorithm: NSGA-II," IEEE Trans. Evol. Comput.,
        vol. 6, no. 2, pp. 182-197, 2002.

    """

    def __init__(
        self,
        params: Dict = None,
        crossover_operator=None,
        mutation_operator=None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Crossover operator applied to pairs of parents.
            mutation_operator: Mutation operator applied to every child.

        """

        super().__init__()
        self.crossover_operator = crossover_operator or SBXCrossover()
        self.mutation_operator = mutation_operator or PolynomialMutation()
        self.build(params)

    @property
    def rank(self) -> np.ndarray:
        """Non-dominated front index of each agent (0 is the best front)."""
        return self._rank

    @rank.setter
    def rank(self, rank: np.ndarray) -> None:
        self._rank = np.asarray(rank)

    @property
    def crowding_distance(self) -> np.ndarray:
        """Crowding distance of each agent inside its own front."""
        return self._crowding_distance

    @crowding_distance.setter
    def crowding_distance(self, crowding_distance: np.ndarray) -> None:
        self._crowding_distance = np.asarray(crowding_distance)

    def compile(self, space: _MultiObjectiveSpace) -> None:
        """Compiles additional information that is used by this optimizer.

        Args:
            space: A MultiObjectiveSpace object.

        """

        self.crowding_distance = np.zeros(space.n_agents)

    def _fast_non_dominated_sort(self, agents: List[Agent]):
        """Sorts the agents into non-dominated fronts.

        Args:
            agents: List of agents to be sorted.

        Returns:
            (Tuple[List[List[int]], np.ndarray]): Indices of the agents of each front
                (best front first) and the front index of every agent.

        """

        n = len(agents)
        population_fitness = np.array([ag.fit for ag in agents])

        P = population_fitness[:, np.newaxis, :]  # (N, 1, M)
        Q = population_fitness[np.newaxis, :, :]  # (1, N, M)

        # dominance_matrix[i, j] is True iff agent i dominates agent j
        cond_1 = np.all(P <= Q, axis=2)
        cond_2 = np.any(P < Q, axis=2)
        dominance_matrix = cond_1 & cond_2

        # Number of agents dominating each agent (0 means it is in the first front)
        num_dominance = np.sum(dominance_matrix, axis=0)
        local_rank = np.zeros(n, dtype=int)

        current_front = np.where(num_dominance == 0)[0].tolist()
        fronts = [current_front]
        local_rank[current_front] = 0

        aux_rank = 1
        while len(current_front) > 0:
            # Vectorized "peeling" of the current front.
            dominated_rows = dominance_matrix[current_front]  # (|front|, n)
            removed = dominated_rows.sum(axis=0)
            num_dominance = num_dominance - removed

            # q joins the next front when its LAST dominator has been processed.
            released = np.flatnonzero((removed > 0) & (num_dominance == 0))

            # Orders the released agents as the original loop-based implementation
            # would (by their last dominator, then by index), keeping results identical
            if released.size > 1:
                last_dominator = (
                    dominated_rows.shape[0]
                    - 1
                    - np.argmax(dominated_rows[::-1][:, released], axis=0)
                )
                released = released[np.lexsort((released, last_dominator))]

            next_front = released.tolist()
            local_rank[released] = aux_rank

            if len(next_front) > 0:
                fronts.append(next_front)
            current_front = next_front
            aux_rank += 1

        return fronts, local_rank

    def _calculate_crowding_distance(
        self, front: List, agents: List[Agent]
    ) -> np.ndarray:
        """Calculates the crowding distance of the agents of a single front.

        Args:
            front: Indices (in `agents`) of the agents that belong to the front.
            agents: List of agents.

        Returns:
            (np.ndarray): Crowding distance of each agent of the front, in the same
                order as `front`. Boundary agents receive an infinite distance.

        """

        n_agents_in_front = len(front)
        distances = np.zeros(n_agents_in_front)

        # Every agent of a front with at most two agents is a boundary one
        if n_agents_in_front <= 2:
            distances[:] = np.inf
            return distances

        n_objectives = len(agents[0].fit)
        fit_values = np.array(
            [agents[idx].fit for idx in front]
        )  # Shape: (len(front), M)

        for m in range(n_objectives):
            obj_m = fit_values[:, m]
            sorted_order = np.argsort(obj_m)
            sorted_obj = obj_m[sorted_order]

            distances[sorted_order[0]] = np.inf
            distances[sorted_order[-1]] = np.inf

            # All agents share the same value: this objective adds no spread
            amplitude = sorted_obj[-1] - sorted_obj[0]
            if amplitude == 0:
                continue

            # Normalized gap between the two neighbours of each interior agent
            distances[sorted_order[1:-1]] += (
                sorted_obj[2:] - sorted_obj[:-2]
            ) / amplitude

        return distances

    def _tournament_selection(
        self, agents: List[Agent], n_selected: int = None
    ) -> np.ndarray:
        """Selects parents through binary tournaments (crowded-comparison operator).

        The lower rank wins and, on ties, the larger crowding distance.

        Args:
            agents: List of agents taking part in the tournaments.
            n_selected: Number of parents to select (defaults to `len(agents)`).

        Returns:
            (np.ndarray): Indices of the selected parents.

        """

        N = len(agents)
        n_selected = N if n_selected is None else n_selected

        competitors_A = np.random.randint(0, N, size=n_selected)
        competitors_B = np.random.randint(0, N, size=n_selected)

        cond_ranking = self.rank[competitors_A] < self.rank[competitors_B]
        cond_tie = (self.rank[competitors_A] == self.rank[competitors_B]) & (
            self.crowding_distance[competitors_A]
            > self.crowding_distance[competitors_B]
        )

        victory_A = cond_ranking | cond_tie
        selected = np.where(victory_A, competitors_A, competitors_B)

        return selected

    def _create_offspring(self, space: _MultiObjectiveSpace) -> List[Agent]:
        """Creates the offspring population through selection, crossover and mutation.

        Args:
            space: A MultiObjectiveSpace object.

        Returns:
            (List[Agent]): `n_agents` new (not yet evaluated) agents.

        """

        N = len(space.agents)

        # Each pair of parents yields two children, so ceil(N / 2) pairs are
        # enough to build an offspring population of exactly N agents.
        n_pairs = (N + 1) // 2
        parents_idx = self._tournament_selection(space.agents, 2 * n_pairs)

        parents1 = [space.agents[int(i)] for i in parents_idx[:n_pairs]]
        parents2 = [space.agents[int(i)] for i in parents_idx[n_pairs:]]

        crossed = self.crossover_operator(parents1, parents2)[:N]
        mutated = self.mutation_operator(crossed)

        return mutated

    def _select_survivors(
        self, combined_population: List[Agent], space: _MultiObjectiveSpace
    ):
        """Selects the next population from the union of parents and offspring.

        Whole fronts are kept while they fit; the front that overflows is truncated
        by keeping its agents with the largest crowding distance.

        Args:
            combined_population: Parents followed by the evaluated offspring.
            space: A MultiObjectiveSpace object.

        Returns:
            (Tuple[List[Agent], np.ndarray, np.ndarray]): Survivors, their ranks and
                their crowding distances.

        """

        fronts, _ = self._fast_non_dominated_sort(combined_population)

        new_population = []
        new_ranks = []
        new_crowding = []
        n_agents = len(space.agents)

        for front_idx, front in enumerate(fronts):
            if len(new_population) >= n_agents:
                break

            crowding = self._calculate_crowding_distance(front, combined_population)

            if len(new_population) + len(front) <= n_agents:
                for idx, cd in zip(front, crowding):
                    new_population.append(combined_population[idx])
                    new_ranks.append(front_idx)
                    new_crowding.append(cd)
            else:
                # Last front only partially fits: keeps its least crowded agents
                remaining = n_agents - len(new_population)

                top_indices = np.argsort(crowding)[-remaining:][::-1]

                for local_idx in top_indices:
                    global_idx = front[local_idx]
                    new_population.append(combined_population[global_idx])
                    new_ranks.append(front_idx)
                    new_crowding.append(crowding[local_idx])

        return (
            new_population,
            np.array(new_ranks, dtype=int),
            np.array(new_crowding, dtype=float),
        )

    def update(self, space: _MultiObjectiveSpace, function) -> None:
        """Performs one generation: creates, evaluates and selects the offspring.

        Args:
            space: A MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        offspring = self._create_offspring(space)
        agent_shape = space.agents[0].position.shape

        for i in range(len(offspring)):
            offspring[i].position = offspring[i].position.reshape(agent_shape)
            offspring[i].fit = function(offspring[i].position).flatten()

        combined_population = space.agents + offspring
        new_pop, new_ranks, new_crowding = self._select_survivors(
            combined_population, space
        )

        space.agents = new_pop
        self.rank = new_ranks
        self.crowding_distance = new_crowding

    def evaluate(self, space, function):
        """Evaluates the initial population and computes its ranks and crowding.

        Offspring are evaluated inside `update`, so this method replaces itself
        with a no-op after its first call.

        Args:
            space: A MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        for agent in space.agents:
            agent.fit = function(agent.position).flatten()

        fronts, local_rank = self._fast_non_dominated_sort(space.agents)
        self.rank = local_rank
        self.crowding_distance = np.zeros(len(space.agents))

        for front in fronts:
            if not front:
                continue
            front_indices = np.array(front)
            self.crowding_distance[front_indices] = self._calculate_crowding_distance(
                front, space.agents
            )

        self.evaluate = lambda: None


class NSGA2Tensor(MultiObjectiveOptimizer, TensorizedMultiObjectiveOptimizer):
    """Tensorized NSGA-II, following the general tensorization methodology of:

    Z. Liang, H. Li, N. Yu, K. Sun, and R. Cheng, "Bridging Evolutionary
    Multiobjective Optimization and GPU Acceleration via Tensorization,"
    IEEE Trans. Evol. Comput., vol. 30, no. 1, pp. 420-434, Feb. 2026.
    """

    def __init__(
        self,
        params: dict = None,
        crossover_operator=None,
        mutation_operator=None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Tensorized crossover operator applied to the parents.
            mutation_operator: Tensorized mutation operator applied to the children.

        """

        logger.info("Overriding class: MultiObjectiveOptimizer -> NSGA2 (Tensorized).")

        super().__init__()

        self.crossover_operator = crossover_operator or SBXCrossoverTensor(
            env=Environment("numpy", "float32")
        )
        self.mutation_operator = mutation_operator or PolynomialMutationTensor(
            env=Environment("numpy", "float32")
        )
        self.rank = None
        self.crowding_distance = None

        self._xp = None  # concrete array module (numpy / cupy), NOT the proxy
        self._use_kernels = False  # fused CUDA kernels available?
        self._n_rounds = 1  # fronts that the last sorting needed

        self.build(params)

        logger.info("Class overrided.")

    @property
    def rank(self):
        """Non-dominated front index of each agent (0 is the best front)."""
        return self._rank

    @rank.setter
    def rank(self, rank) -> None:
        self._rank = rank

    @property
    def crowding_distance(self):
        """Crowding distance of each agent inside its own front."""
        return self._crowding_distance

    @crowding_distance.setter
    def crowding_distance(self, crowding_distance) -> None:
        self._crowding_distance = crowding_distance

    def compile(self, space: _MultiObjectiveTensorSpace) -> None:
        """Binds the optimizer to the backend of the space.

        Args:
            space: A tensorized MultiObjectiveSpace object.

        """

        xp = space.env.xp

        self._xp = xp.__wrapped__
        self._use_kernels = space.env.use_cuda
        self._n_rounds = 1
        # The operators must run on the same backend as the space
        self.crossover_operator.env = space.env
        self.mutation_operator.env = space.env

        self.rank = xp.zeros(space.n_agents, dtype=xp.int32)
        self.crowding_distance = xp.zeros(space.n_agents, dtype=space.env.dtype)

    def _find_dominators(self, F: Any) -> Any:
        """Computes the bits of the dominance relation, 32 dominators per word."""

        n = len(F)
        dominators = self._xp.empty(n * ((n + 31) // 32), dtype=np.uint32)
        kernel = _get_fused_kernel(self._xp, "dominators", F.shape[1])

        return kernel(F, n, dominators, size=dominators.size)

    def _find_fronts(self, state: Tuple[Any, ...], fronts: range) -> np.ndarray:
        """Finds some fronts with the CUDA kernels.

        Args:
            state: Bits of the dominance relation, rank of each solution, first word
                that may have an active dominator of each solution, and bits of the
                active solutions. The last three are updated.
            fronts: Fronts to be found.

        Returns:
            (np.ndarray): Number of solutions up to each one of the fronts.

        """

        xp = self._xp
        dominators, ranks, starts, active = state
        n = len(ranks)

        for front in fronts:
            _get_fused_kernel(xp, "front", 1)(
                ranks, starts, dominators, active, n, front, ranks, starts
            )
            _get_fused_kernel(xp, "active", 1)(ranks, n, active)

        limits = xp.arange(fronts.start, fronts.stop, dtype=xp.int32)
        return xp.sum(ranks <= limits[:, None], axis=1).get()

    def _nondominated_sort(self, F: Any, n_required: int) -> Tuple[Any, int]:
        """Non-dominated sorting, which stops after ranking enough solutions.

        Args:
            F: Objective values of shape (N, M).
            n_required: Minimum number of solutions to be ranked.

        Returns:
            (Tuple[Any, int]): Front index of each solution and number of fronts that
                hold the first `n_required` solutions.

        """

        xp, n = self._xp, len(F)
        ranks = xp.full(n, _UNRANKED, dtype=xp.int32)

        if self._use_kernels:
            starts = xp.zeros(n, dtype=xp.int32)
            active = xp.full((n + 31) // 32, 0xFFFFFFFF, dtype=xp.uint32)
            state = self._find_dominators(F), ranks, starts, active

            fronts = range(self._n_rounds)
            while True:
                n_ranked = self._find_fronts(state, fronts)
                if n_ranked[-1] >= n_required:
                    break
                fronts = range(fronts.stop, fronts.stop + max(1, fronts.stop // 2))
            self._n_rounds = fronts[int(np.argmax(n_ranked >= n_required))] + 1

            return ranks, self._n_rounds

        no_worse = xp.ones((n, n), dtype=bool)
        for f in F.T:
            no_worse &= f[:, None] <= f
        dominance = (no_worse & ~no_worse.T).astype(xp.float32)
        n_dominators = dominance.sum(axis=0)

        n_ranked = n_fronts = 0
        while n_ranked < n_required:
            front = xp.flatnonzero(n_dominators == 0)
            ranks[front] = n_fronts
            n_dominators -= dominance[front].sum(axis=0)
            n_dominators[front] = -1
            n_ranked += len(front)
            n_fronts += 1

        return ranks, n_fronts

    def _compute_crowding(self, F: Any, ranks: Any, n_fronts: int) -> Any:
        """Crowding distance of every solution within its own front.

        Args:
            F: Objective values of shape (N, M).
            ranks: Front index of each solution, of shape (N,).
            n_fronts: Number of fronts whose distances are needed.

        Returns:
            (Any): Crowding distance of shape (N,), infinite for boundary solutions.
        """

        xp, (n, n_objectives) = self._xp, F.shape

        # Sorting by (objective, rank, value) makes each front a contiguous segment
        objectives = xp.arange(n_objectives, dtype=xp.int32)[:, None]
        segments = (xp.minimum(ranks, n_fronts) + (n_fronts + 1) * objectives).ravel()
        values = F.T.ravel()
        order = xp.lexsort(xp.stack((values, segments.astype(F.dtype))))
        segments, values = segments[order], values[order]

        if self._use_kernels:
            kernel = _get_fused_kernel(xp, "gap", 1)
            gaps = kernel(segments, segments, values, len(order))
        else:
            first = xp.searchsorted(segments, segments, side="left")
            last = xp.searchsorted(segments, segments, side="right") - 1
            position = xp.arange(len(order))
            previous = values[xp.maximum(position - 1, 0)]
            following = values[xp.minimum(position + 1, len(order) - 1)]

            scale = values[last] - values[first]
            gaps = (following - previous) / xp.where(scale == 0, 1e-9, scale)
            # The gap between infinite values is undefined
            gaps = xp.where(xp.isnan(gaps), 0, gaps)
            gaps = xp.where((position == first) | (position == last), xp.inf, gaps)

        distances = xp.empty(len(order), dtype=F.dtype)
        distances[order] = gaps

        return distances.reshape(n_objectives, n).sum(axis=0)

    def _select(
        self, space: _MultiObjectiveTensorSpace, X_off: Any, F_off: Any
    ) -> None:
        """Selects the next population from the union of parents and offspring.

        Args:
            space: Space containing the parents.
            X_off: Decision variables of the offspring.
            F_off: Objective values of the offspring.

        """

        F = self._xp.concatenate([space.F, F_off], axis=0)

        ranks, n_fronts = self._nondominated_sort(F, space.X.shape[0])
        crowding = self._compute_crowding(F, ranks, n_fronts)

        self._replace(space, X_off, F, ranks, crowding, n_fronts)

    def _sort_solutions(self, ranks: Any, crowding: Any, n_agents: int) -> Any:
        """Sorts by rank and, inside a front, by decreasing crowding distance."""

        xp = self._xp
        keys = xp.stack((-crowding, ranks.astype(crowding.dtype)))

        return xp.lexsort(keys)[:n_agents]

    def _replace(
        self,
        space: _MultiObjectiveTensorSpace,
        X_off: Any,
        F: Any,
        ranks: Any,
        crowding: Any,
        n_fronts: int,
    ) -> None:
        """Replaces the population by the best solutions.

        Args:
            space: Space containing the parents.
            X_off: Decision variables of the offspring.
            F: Objective values of the parents, followed by the ones of the offspring.
            ranks: Front index of each row of `F`.
            crowding: Crowding distance of each row of `F`.
            n_fronts: Number of fronts that hold the survivors.

        """

        rows = self._sort_solutions(ranks, crowding, space.X.shape[0])

        space.X = self._xp.concatenate([space.X, X_off], axis=0)[rows]
        space.F = F[rows]
        self.rank, self.crowding_distance = ranks[rows], crowding[rows]

    def _tournament_selection(self, n_parents: int) -> Any:
        """Selects parents through binary tournaments (crowded comparison).

        Args:
            n_parents: Number of parents.

        Returns:
            (Any): Indices of the selected parents, of shape (n_parents,).

        """

        xp, n_agents = self._xp, len(self.rank)

        # Two different competitors. `randint` would synchronize the GPU with the host
        u = xp.random.random((2, n_parents))
        if self._use_kernels:
            kernel = _get_fused_kernel(xp, "tournament", 1)
            return kernel(u[0], u[1], self.rank, self.crowding_distance, n_agents)

        i = (u[0] * n_agents).astype(xp.int64)
        j = (i + 1 + (u[1] * (n_agents - 1)).astype(xp.int64)) % n_agents

        rank_i, rank_j = self.rank[i], self.rank[j]
        crowding_i, crowding_j = self.crowding_distance[i], self.crowding_distance[j]
        prefer_i = (rank_i < rank_j) | ((rank_i == rank_j) & (crowding_i > crowding_j))

        return xp.where(prefer_i, i, j)

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates two children for each pair of parents.

        Args:
            space: Space containing the parents.

        Returns:
            (Any): Decision variables of the offspring.

        """

        xp, n_pairs = self._xp, space.X.shape[0] // 2
        parents = self._tournament_selection(2 * n_pairs)

        X_off = self.crossover_operator(
            space.X[parents[:n_pairs]], space.X[parents[n_pairs:]], space.lb, space.ub
        )
        X_off = xp.concatenate(X_off, axis=0)

        return self.mutation_operator(X_off, space.lb, space.ub).astype(
            space.X.dtype, copy=False
        )

    def update(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        """Performs one generation: creates, evaluates and selects the offspring.

        Args:
            space: A tensorized MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        X_off = self._create_offspring(space)
        F_off = self._compute_fit(space, function, X_off)
        self._select(space, X_off, F_off)

    def evaluate(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the initial population and computes its ranks and crowding.

        Offspring are evaluated inside `update`, so this method replaces itself
        with a no-op after its first call.

        Args:
            space: A tensorized MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        space.F = self._compute_fit(space, function, space.X)
        self.rank, n_fronts = self._nondominated_sort(space.F, space.n_agents)
        self.crowding_distance = self._compute_crowding(space.F, self.rank, n_fronts)

        self.evaluate = lambda: None


class NSGA2Cuda(NSGA2Tensor):
    """NSGA-II with CuPy RawKernels.

    References:
        J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
        Parallel random numbers: As easy as 1, 2, 3.
        International Conference for High Performance Computing (2011).

    """

    def __init__(
        self,
        params: dict = None,
        crossover_operator=None,
        mutation_operator=None,
    ) -> None:
        """Initialization method.

        Args:
            params: Contains key-value parameters to the meta-heuristics.
            crossover_operator: Tensorized crossover operator applied to the parents.
            mutation_operator: Tensorized mutation operator applied to the children.

        """

        super().__init__(params, crossover_operator, mutation_operator)

        # Populated in `compile`
        self._options = None  # constants of the kernels
        self._variation = None  # kernel that creates the offspring
        self._mating = None  # (2 * n_agents,) ranks and crowding distances
        self._n_agents = None  # number of agents, stored on the device

    def compile(self, space: _MultiObjectiveTensorSpace) -> None:
        """Binds the optimizer to the space and compiles the kernels.

        Args:
            space: A tensorized MultiObjectiveSpace object.

        """

        if not space.env.use_cuda:
            raise e.ValueError("`NSGA2Cuda` requires a space with the `cupy` backend")

        super().compile(space)

        dtype = space.X.dtype
        self._options = (
            f"-DREAL={cuda.real_type(dtype)}",
            f"-DN_OBJ={space.n_objectives}",
            f"-DBLOCK_SIZE={cuda.BLOCK_SIZE}",
        )
        self._n_agents = self._xp.asarray(space.n_agents, dtype=np.int32)
        self._variation = CudaVariation(space, space.n_agents // 2, 2, _MATING_SRC)
        for name in (
            "find_dominators",
            "find_front",
            "compute_crowding",
            "find_survivors",
        ):
            self._get_kernel(name).compile()
        cuda.get_copy_kernel(self._xp, dtype, space.n_objectives).compile()

    def _get_kernel(self, name: str) -> Any:
        return cuda.get_kernel(self._xp, _NSGA2_KERNELS_SRC, name, self._options)

    def _find_dominators(self, F: Any) -> Any:
        """Computes the bits of the dominance relation, 32 dominators per word."""

        n = len(F)
        n_words = (n + 31) // 32
        dominators = self._xp.empty(n * n_words, dtype=np.uint32)
        cuda.launch(
            self._get_kernel("find_dominators"),
            n * n_words,
            F,
            dominators,
            np.int32(n),
        )

        return dominators

    def _find_fronts(self, state: Tuple[Any, ...], fronts: range) -> np.ndarray:
        """Finds some fronts with the CUDA kernels.

        Args:
            state: Bits of the dominance relation, rank of each solution, first word
                that may have an active dominator of each solution, and bits of the
                active solutions. The last three are updated.
            fronts: Fronts to be found.

        Returns:
            (np.ndarray): Number of solutions up to each one of the fronts.

        """

        dominators, ranks, starts, active = state
        n, n_ranked = len(ranks), self._xp.zeros(len(fronts), dtype=np.int32)
        kernel = self._get_kernel("find_front")

        source, target = active, self._xp.empty_like(active)
        for k, front in enumerate(fronts):
            cuda.launch(
                kernel,
                n,
                dominators,
                source,
                target,
                ranks,
                starts,
                n_ranked[k:],
                np.int32(n),
                np.int32(front),
            )
            source, target = target, source
        if source is not active:
            active[:] = source

        return n_ranked.get()

    def _compute_crowding(self, F: Any, ranks: Any, n_fronts: int) -> Any:
        """Crowding distance of every solution within its own front.

        Args:
            F: Objective values of shape (N, M).
            ranks: Front index of each solution, of shape (N,).
            n_fronts: Number of fronts whose distances are needed.

        Returns:
            (Any): Crowding distance of shape (N,), infinite for boundary solutions.

        """

        n, n_objectives = F.shape
        if n > _PAIRWISE_LIMIT or n * n_objectives > 4 * _PAIRWISE_LIMIT:
            return super()._compute_crowding(F, ranks, n_fronts)

        crowding = self._xp.empty(n, dtype=F.dtype)
        cuda.launch(
            self._get_kernel("compute_crowding"),
            (n + 31) // 32 * cuda.BLOCK_SIZE,
            F,
            ranks,
            crowding,
            np.int32(n),
            np.int32(n_fronts),
        )

        return crowding

    def _set_mating(self) -> None:
        """Stores the ranks and the crowding distances in the format of the kernel."""

        crowding = self.crowding_distance.astype(np.float32).view(np.int32)
        self._mating = self._xp.concatenate([self.rank, crowding])

    def _create_offspring(self, space: _MultiObjectiveTensorSpace) -> Any:
        """Creates two children for each pair of parents.

        Args:
            space: Space containing the parents.

        Returns:
            (Any): Decision variables of the offspring.

        """

        operators = self.crossover_operator, self.mutation_operator
        if not self._variation.supports(*operators):
            return super()._create_offspring(space)

        return self._variation(space.X, *operators, self._mating, space.X.shape[0])

    def _replace(
        self,
        space: _MultiObjectiveTensorSpace,
        X_off: Any,
        F: Any,
        ranks: Any,
        crowding: Any,
        n_fronts: int,
    ) -> None:
        """Replaces the population by the best solutions.

        Args:
            space: Space containing the parents.
            X_off: Decision variables of the offspring.
            F: Objective values of the parents, followed by the ones of the offspring.
            ranks: Front index of each row of `F`.
            crowding: Crowding distance of each row of `F`.
            n_fronts: Number of fronts that hold the survivors.

        """

        xp, n, n_agents = self._xp, len(F), space.X.shape[0]

        if n <= _PAIRWISE_LIMIT:
            rows = xp.empty(n_agents, dtype=np.int32)
            self.rank = xp.empty(n_agents, dtype=np.int32)
            self.crowding_distance = xp.empty(n_agents, dtype=crowding.dtype)
            self._mating = xp.empty(2 * n_agents, dtype=np.int32)
            cuda.launch(
                self._get_kernel("find_survivors"),
                (n + 31) // 32 * cuda.BLOCK_SIZE,
                ranks,
                crowding,
                rows,
                self.rank,
                self.crowding_distance,
                self._mating,
                np.int32(n),
                np.int32(n_agents),
                np.int32(n_fronts),
            )
        else:
            rows = self._sort_solutions(ranks, crowding, n_agents).astype(np.int32)
            self.rank, self.crowding_distance = ranks[rows], crowding[rows]
            self._set_mating()

        space.X, space.F = cuda.copy_rows(xp, space.X, X_off, F, rows, self._n_agents)

    def evaluate(self, space: _MultiObjectiveTensorSpace, function: Function) -> None:
        """Evaluates the initial population and computes its ranks and crowding.

        Args:
            space: A tensorized MultiObjectiveSpace object.
            function: A Function object that will be used as the objective function.

        """

        super().evaluate(space, function)
        self._set_mating()
