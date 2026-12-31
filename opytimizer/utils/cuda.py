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
"""

# Variation operators of a single variable, where `u` is uniform in [0, 1)
VARIATION_SRC = r"""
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
