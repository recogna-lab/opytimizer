"""CUDA sources and helpers shared by the optimizers based on CuPy RawKernels.
"""

import functools
from typing import Any, Tuple

import numpy as np

import opytimizer.utils.exception as e

BLOCK_SIZE = 256

# Philox4x32-10: 4 random words for every pair of counter and key, so the kernels
# draw their own random numbers instead of reading them from memory.
#
# REFERENCE:
# J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw. Parallel random numbers:
# As easy as 1, 2, 3. International Conference for High Performance Computing (2011).
PHILOX_SRC = r"""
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

// Uniform number in [0, 1)
template <typename T>
__device__ inline T uniform(unsigned int word) {
    return sizeof(T) == 8
        ? (T) (word * 2.3283064365386963e-10)
        : (T) (word >> 8) * (T) 5.9604644775390625e-8;
}

// Uniform integer in [0, n)
__device__ inline unsigned int below(unsigned int word, unsigned int n) {
    return __umulhi(word, n);
}
"""

_COPY_ROWS_SRC = r"""
extern "C" __global__ void copy_rows(
    const REAL* __restrict__ X, const REAL* __restrict__ O,
    const REAL* __restrict__ F, REAL* __restrict__ X_new, REAL* __restrict__ F_new,
    const int* __restrict__ rows, const int* __restrict__ n_rows,
    int n_agents, int size
) {
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long n_genes = (long long) n_agents * size;
    if (tid < n_genes) {
        const int row = rows[(int) (tid / size) % *n_rows];
        const long long g = tid % size;
        X_new[tid] = row < n_agents
            ? X[(long long) row * size + g]
            : O[(long long) (row - n_agents) * size + g];
    } else if (tid < n_genes + (long long) n_agents * N_OBJ) {
        const int k = (int) (tid - n_genes);
        const int row = rows[(k / N_OBJ) % *n_rows];
        F_new[k] = F[(long long) row * N_OBJ + k % N_OBJ];
    }
}
"""

_UPDATE_BEST_SRC = r"""
// A single block: its threads split the search for the best agent, and then the copy
// of the variables. Ties are solved by the lowest index, and NaN is never the best.
extern "C" __global__ void update_best(
    const REAL* __restrict__ X, const REAL* __restrict__ F,
    const REAL* __restrict__ position, const REAL* __restrict__ fit,
    REAL* __restrict__ new_position, REAL* __restrict__ new_fit,
    int n_agents, int size
) {
    __shared__ REAL values[BLOCK];
    __shared__ int rows[BLOCK];
    const int t = threadIdx.x;

    REAL value = fit[0];
    int row = -1;
    for (int i = t; i < n_agents; i += BLOCK) {
        if (F[i] < value) { value = F[i]; row = i; }
    }
    values[t] = value;
    rows[t] = row;

    for (int half = BLOCK / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) {
            const int o = t + half;
            const bool tie = values[o] == values[t]
                && (unsigned int) rows[o] < (unsigned int) rows[t];
            if (values[o] < values[t] || tie) {
                values[t] = values[o];
                rows[t] = rows[o];
            }
        }
    }
    __syncthreads();

    row = rows[0];
    const REAL* source = row < 0 ? position : X + (size_t) row * size;
    for (int g = t; g < size; g += BLOCK) new_position[g] = source[g];
    if (t == 0) new_fit[0] = values[0];
}
"""


def real_type(dtype: Any) -> str:
    """Returns the C type of a floating `dtype`, which RawKernels are compiled for."""

    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise e.TypeError("`dtype` should be `float32` or `float64`")

    return "float" if dtype == np.float32 else "double"


@functools.lru_cache(maxsize=None)
def get_kernel(xp: Any, source: str, name: str, options: Tuple[str, ...] = ()) -> Any:
    """Returns (and memoizes, per array module) a RawKernel."""

    return xp.RawKernel(source, name, options=options)


def launch(kernel: Any, n_threads: int, *args) -> None:
    """Launches a RawKernel, whose extra threads should return immediately.

    Args:
        kernel: Kernel to be launched.
        n_threads: Number of threads that have work to do.
        args: Arguments of the kernel.

    """

    kernel(((n_threads + BLOCK_SIZE - 1) // BLOCK_SIZE,), (BLOCK_SIZE,), args)


def probability(p: float) -> np.uint64:
    """Scales a probability, so that a random word `w` satisfies `w < p`."""

    return np.uint64(round(min(max(p, 0.0), 1.0) * 2**32))


def random_key(xp: Any) -> Any:
    """Draws a key for Philox, which stays on the device, from `cupy.random`."""

    return xp.random.randint(0, 2**32, size=2, dtype=np.uint32)


def get_copy_kernel(xp: Any, dtype: Any, n_objectives: int) -> Any:
    """Returns the kernel used by `copy_rows`."""

    options = (f"-DREAL={real_type(dtype)}", f"-DN_OBJ={n_objectives}")

    return get_kernel(xp, _COPY_ROWS_SRC, "copy_rows", options)


def copy_rows(
    xp: Any, X: Any, X_off: Any, F: Any, rows: Any, n_rows: Any
) -> Tuple[Any, Any]:
    """Builds the next population of a multi-objective optimizer.

    Args:
        xp: Array module (cupy).
        X: Decision variables of the parents.
        X_off: Decision variables of the offspring.
        F: Objective values of the parents, followed by the ones of the offspring.
        rows: Rows of `F` that survive, as `int32`.
        n_rows: Number of survivors, as an `int32` that is stored on the device. They
            are repeated until the population is full.

    Returns:
        (Tuple[Any, Any]): Decision variables and objective values of the population.

    """

    n_agents, n_objectives = X.shape[0], F.shape[1]
    size = X.size // n_agents
    X_new = xp.empty(X.shape, dtype=X.dtype)
    F_new = xp.empty((n_agents, n_objectives), dtype=F.dtype)

    launch(
        get_copy_kernel(xp, X.dtype, n_objectives),
        n_agents * (size + n_objectives),
        xp.ascontiguousarray(X),
        xp.ascontiguousarray(X_off),
        F,
        X_new,
        F_new,
        rows,
        n_rows,
        np.int32(n_agents),
        np.int32(size),
    )

    return X_new, F_new


def update_best(xp: Any, X: Any, F: Any, position: Any, fit: Any) -> Tuple[Any, Any]:
    """Finds the best solution of a population, if it improves the best one so far.

    Args:
        xp: Array module (cupy).
        X: Positions of the population.
        F: Fitness of the population, of shape (n_agents,).
        position: Position of the best solution so far.
        fit: Fitness of the best solution so far.

    Returns:
        (Tuple[Any, Any]): Position and fitness of the best solution, as new arrays.

    """

    options = (f"-DREAL={real_type(X.dtype)}", f"-DBLOCK={BLOCK_SIZE}")
    new_position = xp.empty(position.shape, dtype=X.dtype)
    new_fit = xp.empty((), dtype=X.dtype)

    launch(
        get_kernel(xp, _UPDATE_BEST_SRC, "update_best", options),
        BLOCK_SIZE,
        X,
        F,
        position,
        fit,
        new_position,
        new_fit,
        np.int32(X.shape[0]),
        np.int32(position.size),
    )

    return new_position, new_fit
