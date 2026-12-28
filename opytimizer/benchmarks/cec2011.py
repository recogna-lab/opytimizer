"""CEC 2011 real-world numerical optimization suite (F1-F20).

The functions follow the organizers' reference MATLAB code, which is what the results
of the competition were computed with. Where the code differs from the technical
report, the code is followed; the relevant differences are listed in the docstring of
each function. F21 and F22 (the Messenger and Cassini 2 spacecraft trajectories) are
not included, since they depend on an orbital mechanics simulator.

F11-F20 (problems 11.1 to 11.10 of the report) include the penalties of their
constraints in the objective.

References:
    S. Das and P. N. Suganthan, "Problem definitions and evaluation criteria for CEC
    2011 competition on testing evolutionary algorithms on real world optimization
    problems," Technical Report, Jadavpur University and Nanyang Technological
    University, 2010.

"""

import functools
import math
from pathlib import Path

import numpy as np

from opytimizer.benchmarks._base import _RealWorldBenchmark
from opytimizer.benchmarks._utils import _round

_DATA_DIR = Path(__file__).resolve().parent / "data" / "cec2011"


@functools.lru_cache(maxsize=None)
def _load(name: str) -> np.ndarray:
    """Reads one of the tables of the suite."""
    return np.loadtxt(_DATA_DIR / f"{name}.txt", ndmin=2)


def _excess(x, lower, upper, xp):
    """Distance of each element to [lower, upper], counted twice as in the suite."""
    return 2 * (xp.maximum(lower - x, 0.0) + xp.maximum(x - upper, 0.0))


# Coefficients of the Dormand-Prince (4, 5) pair and of its dense output
_RK_A = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_RK_E = (71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)
_RK_DENSE = (
    (1, -183 / 64, 37 / 12, -145 / 128),
    (0, 0, 0, 0),
    (0, 1500 / 371, -1000 / 159, 1000 / 371),
    (0, -125 / 32, 125 / 12, -375 / 64),
    (0, 9477 / 3392, -729 / 106, 25515 / 6784),
    (0, -11 / 7, 11 / 3, -55 / 28),
    (0, 3 / 2, -4, 5 / 2),
)


@np.errstate(over="ignore", invalid="ignore")
def _ode45(derivative, y0, t_final, xp, rtol=1e-1, atol=1e-6):
    """Integrates a batch of autonomous systems with the step control of `ode45`.

    The competition integrates F3 and F4 with a loose tolerance and F4 sums over the
    points returned by the solver, so their values depend on the steps it takes.

    Args:
        derivative: Callable mapping states of shape (N, S) to their derivatives.
        y0: Initial states of shape (N, S).
        t_final: Final time, starting from zero.
        xp: Array module (numpy / cupy).
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        (Tuple[Any, Any]): Final states of shape (N, S) and the sum of the squared
            states over the returned points, with their number, of shape (N, 2).

    """

    threshold = atol / rtol
    n = y0.shape[0]
    y, f0 = y0, derivative(y0)
    t = xp.zeros(n, dtype=y.dtype)
    rate = xp.max(xp.abs(f0) / xp.maximum(xp.abs(y), threshold), axis=1)
    rate = rate / (0.8 * rtol**0.2)
    size = 1 / xp.maximum(rate, 1 / (0.1 * t_final))

    # Steps shorter than this make no progress, so the integration stops
    shortest = 16 * float(np.finfo(np.dtype(str(y.dtype))).eps) * t_final

    active, retry = xp.ones(n, dtype=bool), xp.zeros(n, dtype=bool)
    total = xp.stack((xp.sum(y**2, axis=1), xp.ones(n, dtype=y.dtype)), axis=1)

    while bool(active.any()):
        size = xp.where(retry, size, xp.minimum(size, 0.1 * t_final))
        last = ~retry & (1.1 * size >= t_final - t)
        size = xp.where(last & active, t_final - t, size)
        h = size[:, None]

        k = [f0]
        for row in _RK_A:
            step = sum(a * ki for a, ki in zip(row, k) if a)
            k.append(derivative(y + h * step))
        y_new = y + h * step

        error = sum(c * ki for c, ki in zip(_RK_E, k) if c)
        scale = xp.maximum(xp.maximum(xp.abs(y), xp.abs(y_new)), threshold)
        error = size * xp.max(xp.abs(error) / scale, axis=1)

        # Trial steps that overflow are rejected
        error = xp.nan_to_num(error, nan=np.inf, posinf=np.inf)
        ratio = xp.maximum(error / rtol, 1e-30) ** 0.2

        accepted = active & (error <= rtol)
        rejected = active & ~accepted

        # Every step returns its end and three interpolated points
        points = [y_new]
        for s in (0.25, 0.5, 0.75):
            basis = [sum(b * s ** (i + 1) for i, b in enumerate(r)) for r in _RK_DENSE]
            points.append(y + h * sum(b * ki for b, ki in zip(basis, k) if b))
        squares = sum(xp.sum(p**2, axis=1) for p in points)
        total[:, 0] = xp.where(accepted, total[:, 0] + squares, total[:, 0])
        total[:, 1] = xp.where(accepted, total[:, 1] + 4, total[:, 1])

        t = xp.where(accepted, t + size, t)
        y = xp.where(accepted[:, None], y_new, y)
        f0 = xp.where(accepted[:, None], k[-1], f0)

        # Steps only grow right after a step that succeeded at the first attempt
        grown = size / xp.maximum(1.25 * ratio, 0.2)
        shrunk = size * xp.where(retry, 0.5, xp.maximum(0.1, 0.8 / ratio))
        size = xp.where(accepted & ~retry, grown, xp.where(rejected, shrunk, size))
        active = active & ~(accepted & last) & (size > shortest)
        retry = rejected

    return y, total


class _CEC2011(_RealWorldBenchmark):
    """Base class of the CEC 2011 problems."""


def _cluster_bounds(n_variables: int):
    """Bounds of the coordinates of the atoms in F2, F5 and F6."""
    radius = [4 + 0.25 * ((i - 4) // 3) for i in range(4, n_variables + 1)]

    return [0.0] * 3 + [-r for r in radius], [4.0, 4.0, math.pi] + radius


class CEC2011F1(_CEC2011):
    """CEC 2011 F1: parameter estimation for frequency-modulated sound waves."""

    _bounds = [-6.4] * 6, [6.35] * 6
    _best_known_value = 0.0

    def _evaluate(self, X, xp):
        t = xp.arange(101, dtype=X.dtype)[None, :] * (2 * math.pi / 100)

        def wave(a1, w1, a2, w2, a3, w3):
            inner = a2 * xp.sin(w2 * t + a3 * xp.sin(w3 * t))
            return a1 * xp.sin(w1 * t + inner)

        target = wave(1.0, 5.0, -1.5, 4.8, 2.0, 4.9)

        return xp.sum((wave(*(X[:, [i]] for i in range(6))) - target) ** 2, axis=1)


class CEC2011F2(_CEC2011):
    """CEC 2011 F2: Lennard-Jones potential energy of a cluster of 10 atoms."""

    _bounds = _cluster_bounds(30)
    _best_known_value = -28.422532

    def _evaluate(self, X, xp):
        atoms = X.reshape(X.shape[0], -1, 3)
        i, j = np.triu_indices(atoms.shape[1], 1)
        squared = xp.sum((atoms[:, i] - atoms[:, j]) ** 2, axis=2)

        # Coincident atoms have an infinite (huge) repulsion
        inverse = 1 / xp.maximum(squared, 1e-6) ** 3

        return xp.sum(inverse * (inverse - 2), axis=1)


# fmt: off
_CATALYST = np.array([
    [2.918487e-03, -8.045787e-03, 6.749947e-03, -1.416647e-03],
    [9.509977e+00, -3.500994e+01, 4.283329e+01, -1.733333e+01],
    [2.682093e+01, -9.556079e+01, 1.130398e+02, -4.429997e+01],
    [2.087241e+02, -7.198052e+02, 8.277466e+02, -3.166655e+02],
    [1.350005e+00, -6.850027e+00, 1.216671e+01, -6.666689e+00],
    [1.921995e-02, -7.945320e-02, 1.105660e-01, -5.033333e-02],
    [1.323596e-01, -4.692550e-01, 5.539323e-01, -2.166664e-01],
    [7.339981e+00, -2.527328e+01, 2.993329e+01, -1.199999e+01],
    [-3.950534e-01, 1.679353e+00, -1.777829e+00, 4.974987e-01],
    [-2.504665e-05, 1.005854e-02, -1.986696e-02, 9.833470e-03],
])
# fmt: on


class CEC2011F3(_CEC2011):
    """CEC 2011 F3: bifunctional catalyst blend optimal control.

    As in the reference code, the system is integrated up to t = 0.78 (instead of
    2000) and the final benzene concentration is minimized.
    """

    _bounds = [0.6], [0.9]
    _best_known_value = 1.1514891e-5

    def _evaluate(self, X, xp):
        powers = X ** xp.arange(4, dtype=X.dtype)[None, :]
        k = powers @ xp.asarray(_CATALYST, dtype=X.dtype).T
        k1, k2, k3, k4, k5, k6, k7, k8, k9, k10 = k.T

        def derivative(y):
            x1, x2, _, x4, x5, x6, x7 = y.T
            dx5 = k3 * x2 + k6 * x4 - (k4 + k5 + k8 + k9) * x5 + k7 * x6 + k10 * x7
            rows = (
                -k1 * x1,
                k1 * x1 - (k2 + k3) * x2 + k4 * x5,
                k2 * x2,
                -k6 * x4 + k5 * x5,
                dx5,
                k8 * x5 - k7 * x6,
                k9 * x5 - k10 * x7,
            )
            return xp.stack(rows, axis=1)

        y0 = xp.zeros((X.shape[0], 7), dtype=X.dtype)
        y0[:, 0] = 1.0

        return 1000 * _ode45(derivative, y0, 0.78, xp)[0][:, 6]


class CEC2011F4(_CEC2011):
    """CEC 2011 F4: optimal control of a non-linear stirred tank reactor.

    The problem is unconstrained; the initialization range of the report is used as
    its domain. As in the reference code, the performance index is summed over the
    points returned by the integrator, instead of being integrated.
    """

    _bounds = [0.0], [5.0]
    _best_known_value = 13.7707622

    def _evaluate(self, X, xp):
        u = X[:, 0]

        def derivative(y):
            x1, x2 = y[:, 0], y[:, 1]
            reaction = (x2 + 0.5) * xp.exp(25 * x1 / (x1 + 2))
            dx1 = -(2 + u) * (x1 + 0.25) + reaction
            return xp.stack((dx1, 0.5 - x2 - reaction), axis=1)

        y0 = xp.full((X.shape[0], 2), 0.09, dtype=X.dtype)
        total = _ode45(derivative, y0, 0.78, xp)[1]

        return total[:, 0] + 0.1 * u**2 * total[:, 1]


class _Tersoff(_CEC2011):
    """Tersoff potential energy of a cluster of 10 silicon atoms.

    The cosine of the bond angles uses the cube of the opposite distance, as in the
    reference code.
    """

    _bounds = _cluster_bounds(30)

    # R1, R2, A, B, lambda_1, lambda_2, lambda_3, c, d, n, gamma, h
    _parameters = ()

    def _evaluate(self, X, xp):
        R1, R2, A, B, l1, l2, l3, c, d, n, gamma, h = self._parameters
        N = X.shape[1] // 3
        atoms = X.reshape(X.shape[0], N, 3)
        eye = xp.eye(N, dtype=bool)

        r = xp.sqrt(xp.sum((atoms[:, :, None] - atoms[:, None]) ** 2, axis=3))
        r = xp.maximum(r, 1e-6)
        cutoff = 0.5 - 0.5 * xp.sin(math.pi / 2 * xp.clip((r - R1) / R2, -1.0, 1.0))
        cutoff = xp.where(eye, 0.0, cutoff)

        # Indices (i, j, k): bonds ij and ik, and the opposite side kj
        ij, ik, kj = r[:, :, :, None], r[:, :, None, :], r[:, None, :, :]
        cosine = (ik**2 + ij**2 - kj**3) / (2 * ik * ij)
        angular = 1 + c**2 / d**2 - c**2 / (d**2 + (h - cosine) ** 2)
        limits = np.finfo(np.dtype(str(X.dtype)))
        largest = 0.4 * math.log(float(limits.max))
        decay = xp.exp(xp.minimum(l3**3 * (ij - ik) ** 3, largest))
        zeta = xp.where(eye[None, None], 0.0, cutoff[:, :, None, :] * angular * decay)
        zeta = xp.sum(zeta, axis=3)

        # (1 + (gamma * zeta)^n)^(-1 / 2n), without overflowing for large zeta
        exponent = n * xp.log(xp.maximum(gamma * zeta, float(limits.tiny)))
        order = xp.exp(-xp.logaddexp(xp.zeros_like(exponent), exponent) / (2 * n))
        energy = cutoff * (A * xp.exp(-l1 * r) - order * B * xp.exp(-l2 * r)) / 2

        return xp.sum(energy, axis=(1, 2))


class CEC2011F5(_Tersoff):
    """CEC 2011 F5: Tersoff potential minimization for the model Si(B)."""

    _best_known_value = -36.849554632

    # fmt: off
    _parameters = (
        3.0, 0.2, 3.2647e3, 9.5373e1, 3.2394, 1.3258, 1.3258, 4.8381, 2.0417, 22.956,
        0.33675, 0.0,
    )
    # fmt: on


class CEC2011F6(_Tersoff):
    """CEC 2011 F6: Tersoff potential minimization for the model Si(C)."""

    _best_known_value = -29.1661

    # fmt: off
    _parameters = (
        2.85, 0.15, 1.8308e3, 4.7118e2, 2.4799, 1.7322, 1.7322, 1.0039e5, 1.6218e1,
        7.8734e-1, 1.0999e-6, -5.9826e-1,
    )
    # fmt: on


class CEC2011F7(_CEC2011):
    """CEC 2011 F7: spread spectrum radar polyphase code design.

    The reference code does not include the negated samples of the report, and its
    value is never lower than 0.5.
    """

    _bounds = [0.0] * 20, [2 * math.pi] * 20
    _best_known_value = 0.5

    def _evaluate(self, X, xp):
        N, n = X.shape
        zeros = xp.zeros((N, 1), dtype=X.dtype)
        cumulative = xp.concatenate((zeros, xp.cumsum(X, axis=1)), axis=1)

        samples = [xp.full(N, 0.5, dtype=X.dtype)]
        for i in range(1, n + 1):
            j = np.arange(i, n + 1)
            phases = cumulative[:, j] - cumulative[:, np.abs(2 * i - j - 1)]
            samples.append(xp.sum(xp.cos(phases), axis=1))
            j = j[1:]
            if len(j):
                phases = cumulative[:, j] - cumulative[:, np.abs(2 * i - j)]
                samples.append(0.5 + xp.sum(xp.cos(phases), axis=1))

        return xp.max(xp.stack(samples, axis=1), axis=1)


# Graver's 6-bus system: from, to, reactance, capacity and cost of each line
_LINES = np.array(
    [
        [1, 2, 0.4, 1, 0],
        [1, 4, 0.6, 0.8, 0],
        [1, 5, 0.2, 1, 0],
        [2, 3, 0.2, 1, 0],
        [2, 4, 0.4, 1, 0],
        [3, 5, 0.2, 1, 0],
        [6, 2, 0.3, 1, 0],
    ]
)
_CANDIDATES = np.array(
    [
        [1, 2, 0.4, 1, 40],
        [1, 3, 0.38, 1, 38],
        [1, 4, 0.6, 0.8, 60],
        [1, 5, 0.2, 1, 20],
        [1, 6, 0.68, 0.7, 68],
        [2, 3, 0.2, 1, 20],
        [2, 4, 0.4, 1, 40],
        [2, 5, 0.31, 1, 31],
        [6, 2, 0.3, 1, 30],
        [3, 4, 0.69, 0.82, 59],
        [3, 5, 0.2, 1, 20],
        [6, 3, 0.48, 1, 48],
        [4, 5, 0.63, 0.75, 63],
        [4, 6, 0.30, 1, 30],
        [5, 6, 0.61, 0.78, 61],
    ]
)


class CEC2011F8(_CEC2011):
    """CEC 2011 F8: transmission network expansion planning (Graver's 6-bus system).

    Each variable, rounded up, is the index of a candidate line to be built.
    """

    _bounds = [0.0] * 7, [15.0] * 7
    _best_known_value = 220.0

    # Generation minus load of each bus
    _injection = (0.5 - 0.8, -2.4, 1.65 - 0.4, -1.6, -2.4, 5.45)

    def _evaluate(self, X, xp):
        N, n_new = X.shape
        lines = xp.asarray(np.vstack((_LINES, _CANDIDATES)), dtype=X.dtype)
        incidence = np.zeros((len(_LINES) + len(_CANDIDATES), 6))
        for row, (i, j) in enumerate(np.vstack((_LINES, _CANDIDATES))[:, :2]):
            incidence[row, int(i) - 1], incidence[row, int(j) - 1] = 1, -1
        incidence = xp.asarray(incidence, dtype=X.dtype)

        # Number of parallel circuits of each line; the existing ones are always there
        chosen = xp.clip(xp.ceil(X), 1, len(_CANDIDATES)).astype(int) - 1
        built = chosen[:, :, None] == xp.arange(len(_CANDIDATES))[None, None, :]
        built = xp.sum(built, axis=1).astype(X.dtype)
        existing = xp.ones((N, len(_LINES)), dtype=X.dtype)
        circuits = xp.concatenate((existing, built), axis=1)

        susceptance = circuits / lines[None, :, 2]
        B = xp.einsum("nl,li,lj->nij", susceptance, incidence, incidence)
        B[:, 0, 0] = 1e7
        injection = xp.asarray(self._injection, dtype=X.dtype)
        right_side = xp.broadcast_to(injection[None, :, None], (N, 6, 1))
        angles = xp.linalg.solve(B, right_side)[:, :, 0]

        flows = xp.abs(angles @ incidence.T) / lines[None, :, 2]
        overload = circuits * xp.maximum(flows - lines[None, :, 3], 0.0)
        cost = xp.sum(circuits * lines[None, :, 4], axis=1) + 30
        excess = xp.sum(built > 3, axis=1).astype(X.dtype)

        return cost + 5000 * xp.sum(overload, axis=1) + 1000 * excess


@functools.lru_cache(maxsize=None)
def _transmission_data():
    """Constants of F9, computed from the IEEE 30-bus system.

    Returns:
        (Dict[str, np.ndarray]): Generations, demands, bilateral transactions, power
            transfer distribution factors of shape (6, 21, 41) and line charges.

    """

    demand, generation = _load("ieee30_buses").T / 100
    lines = _load("ieee30_lines")
    (start, end), reactance = lines[:, :2].T.astype(int) - 1, lines[:, 2]

    laplacian = np.zeros((30, 30))
    for i, j, x in zip(start, end, reactance):
        laplacian[[i, j], [i, j]] += 1 / x
        laplacian[[i, j], [j, i]] -= 1 / x
    X = np.zeros((30, 30))
    X[1:, 1:] = np.linalg.inv(laplacian[1:, 1:])

    g, d = np.flatnonzero(generation > 0), np.flatnonzero(demand > 0)
    difference = (X[start] - X[end]) / reactance[:, None]
    factors = difference[:, g].T[:, None, :] - difference[:, d].T[None, :, :]

    # Bilateral transactions, in MW, between generator i and load j
    transactions = np.zeros((len(g), len(d)))
    for i, j, power in (
        *((1, 4, 5), (1, 5, 10), (1, 6, 5), (2, 3, 5), (3, 21, 2.5)),
        *((4, 21, 2.5), (4, 16, 15), (5, 12, 2.5), (6, 8, 2.5)),
    ):
        transactions[i - 1, j - 1] = power / 100

    return {
        "generation": generation[g],
        "demand": demand[d],
        "transactions": transactions,
        "factors": np.abs(factors),
        "charges": 100 * reactance / reactance.sum(),
    }


class CEC2011F9(_CEC2011):
    """CEC 2011 F9: large scale transmission pricing (IEEE 30-bus system)."""

    # Charge rates of the generators and of the loads
    _generator_rates = (32.7290, 32.1122, 30.3532, 33.6474, 64.1156, 66.8729)
    # fmt: off
    _load_rates = (
        7.5449, 10.7964, 10.9944, 11.0402, 11.7990, 15.3803, 42.6800, 41.4551, 73.1939,
        57.0430, 45.5920, 43.6553, 61.8002, 59.6409, 57.0279, 51.0749, 67.1070, 60.6623,
        198.6744, 178.9956, 199.9483,
    )
    # fmt: on

    @property
    def _bounds(self):
        data = _transmission_data()
        limit = np.minimum(data["generation"][:, None], data["demand"][None, :])
        limit = (limit - data["transactions"]).ravel()

        return np.zeros_like(limit), limit

    def _evaluate(self, X, xp):
        data = {
            k: xp.asarray(v, dtype=X.dtype) for k, v in _transmission_data().items()
        }
        factors, transactions = data["factors"], data["transactions"]
        exchange = X.reshape(X.shape[0], *transactions.shape)
        total = exchange + transactions

        flows = xp.einsum("nij,ijk->nk", total, factors)
        prices = xp.einsum("nk,ijk->nij", data["charges"] / flows, factors)
        costs = exchange * prices

        # Difference to the charge rates and violation of the power balance, over the
        # loads of each generator (axis 2) and the generators of each load (axis 1)
        value, violation = 0.0, 0.0
        for axis, power, rates in (
            (2, data["generation"], self._generator_rates),
            (1, data["demand"], self._load_rates),
        ):
            net = power - xp.sum(transactions, axis=axis - 1)
            rates = xp.asarray(rates, dtype=X.dtype)
            error = xp.sum(costs, axis=axis) / net - rates
            value = value + xp.sum(error**2, axis=1)
            balance = xp.abs(xp.sum(total, axis=axis) - power)
            violation = violation + 100 * xp.sum(balance, axis=1)

        return value + 5000 * violation


class CEC2011F10(_CEC2011):
    """CEC 2011 F10: circular antenna array design (12 elements).

    As in the reference code, the directivity is not part of the objective and the
    null directions (50 and 120) are used as radians.
    """

    _bounds = [0.2] * 6 + [-180.0] * 6, [1.0] * 6 + [180.0] * 6
    _best_known_value = -21.842513

    # Constant of the reference code
    _pi = 3.141592654

    def _array_factor(self, X, phi, xp):
        """Magnitude of the array factor, of shape (N, A), at the angles `phi`."""
        elements = 2 * self._pi * xp.arange(12, dtype=X.dtype) / 12
        shift = xp.cos(phi[:, None] - elements) - xp.cos(self._pi - elements)
        phases = X[:, 6:] * (self._pi / 180)
        phases = 6 * shift[None] + xp.concatenate((phases, -phases), axis=1)[:, None, :]
        amplitudes = xp.concatenate((X[:, :6], X[:, :6]), axis=1)[:, None, :]

        real = xp.sum(amplitudes * xp.cos(phases), axis=2)
        imaginary = xp.sum(amplitudes * xp.sin(phases), axis=2)

        return xp.sqrt(real**2 + imaginary**2)

    def _evaluate(self, X, xp):
        n = 300
        degrees = xp.linspace(0, 360, n).astype(X.dtype)
        gain = self._array_factor(X, self._pi / 180 * degrees, xp)
        rows = xp.arange(X.shape[0])
        main = xp.argmax(gain, axis=1)
        peak = gain[rows, main]

        # Second highest local maximum, where the domain is circular
        previous, following = xp.roll(gain, 1, axis=1), xp.roll(gain, -1, axis=1)
        lobes = xp.where((gain > previous) & (gain > following), gain, 0.0)
        side_lobe = xp.sort(lobes, axis=1)[:, -2]
        side_lobe = xp.where(side_lobe > 0, side_lobe, peak)
        level = 20 * xp.log10(side_lobe / peak)

        # Beamwidth between the first minima at each side of the main lobe
        index = xp.arange(n)[None, :]
        distance = xp.abs(index - main[:, None])
        minima = (gain < previous) & (gain < following) & (index > 0) & (index < n - 1)
        minima = minima & (distance > 0) & (distance <= n // 2)
        width = 0.0
        for side in (index > main[:, None], index < main[:, None]):
            nearest = xp.min(xp.where(minima & side, distance, n), axis=1)
            angle = xp.abs(degrees[xp.where(nearest < n, nearest, 0)])
            width = width + xp.where(nearest < n, angle, 180.0)

        nulls = xp.asarray([50.0, 120.0], dtype=X.dtype)
        nulls = xp.sum(self._array_factor(X, nulls, xp), axis=1) / peak
        deviation = xp.abs(degrees[main] - 180)
        deviation = xp.where(deviation < 5, 0.0, deviation)

        return level + xp.maximum(width - 80, 0.0) + nulls + deviation


class _Dispatch(_CEC2011):
    """Economic load dispatch of `_n_units` thermal units over `_demand` periods.

    Problems with several periods (dynamic dispatch) limit the ramp between them; the
    static ones limit the ramp from the previous generation of the units.
    """

    _n_units = 6
    _demand = (0.0,)

    # Weights of the power balance, capacity, ramp and prohibited zone violations
    _weights = (1e3, 1e3, 1e5, 1e5)

    @property
    def _bounds(self):
        units = _load(f"units_{self._n_units}")
        n = len(self._demand)

        return np.tile(units[:, 0], n), np.tile(units[:, 1], n)

    def _generations(self, X, xp):
        """Generation of each unit, of shape (N, periods, units)."""
        X = _round(X * 1e4, xp) / 1e4

        return X.reshape(X.shape[0], len(self._demand), -1)

    def _loss(self, P, xp):
        """Transmission losses of each period, of shape (N, periods)."""
        if self._n_units not in (5, 6, 15):
            return 0.0

        B = xp.asarray(_load(f"loss_{self._n_units}"), dtype=P.dtype)
        loss = xp.einsum("nti,ij,ntj->nt", P, B[:-1, :-1], P)

        return _round((loss + P @ B[:-1, -1] + B[-1, -1]) * 1e4, xp) / 1e4

    def _evaluate(self, X, xp):
        P = self._generations(X, xp)
        units = xp.asarray(_load(f"units_{self._n_units}"), dtype=X.dtype)
        low, high, a, b, c, v, w, initial, up, down = units[:, :10].T
        demand = xp.asarray(self._demand, dtype=X.dtype)

        balance = xp.abs(demand + self._loss(P, xp) - xp.sum(P, axis=2))
        capacity = self._capacity(P, low, high, xp)

        if len(self._demand) > 1:
            start, target = P[:, :-1], P[:, 1:]
        else:
            start, target = initial, P
        ramp = _excess(
            target,
            xp.maximum(low, start - down),
            xp.minimum(high, start + up),
            xp,
        )

        zones = 0.0
        for k in (10, 12, 14):
            inside = xp.minimum(P - units[:, k], units[:, k + 1] - P)
            zones = zones + xp.maximum(inside, 0.0)

        cost = a * P**2 + b * P + c + xp.abs(v * xp.sin(w * (low - P)))
        value = xp.sum(cost, axis=(1, 2)) + self._weights[0] * xp.sum(balance, axis=1)
        for weight, term in zip(self._weights[1:], (capacity, ramp, zones)):
            value = value + weight * xp.sum(term, axis=(1, 2))

        return value

    def _capacity(self, P, low, high, xp):
        """Violation of the capacity of each unit."""
        return _excess(P, low, high, xp)


class CEC2011F11(_Dispatch):
    """CEC 2011 F11 (11.1): dynamic economic dispatch of 5 units over 24 hours."""

    _n_units = 5
    # fmt: off
    _demand = (
        410, 435, 475, 530, 558, 608, 626, 654, 690, 704, 720, 740, 704, 690, 654, 580,
        558, 608, 654, 704, 680, 605, 527, 463,
    )
    # fmt: on


class CEC2011F12(_Dispatch):
    """CEC 2011 F12 (11.2): dynamic economic dispatch of 10 units over 24 hours.

    The generation of the tenth unit is fixed at 55 MW, so it is not a variable.
    """

    _n_units = 10
    _weights = (1e3, 1e3, 1e3, 1e5)
    # fmt: off
    _demand = (
        1036, 1110, 1258, 1406, 1480, 1628, 1702, 1776, 1924, 2072, 2146, 2220, 2072,
        1924, 1776, 1554, 1480, 1628, 1776, 2072, 1924, 1628, 1332, 1184,
    )
    # fmt: on

    @property
    def _bounds(self):
        units = _load("units_10")[:9]

        return np.tile(units[:, 0], 24), np.tile(units[:, 1], 24)

    def _generations(self, X, xp):
        P = super()._generations(X, xp)
        fixed = xp.full((*P.shape[:2], 1), 55.0, dtype=P.dtype)

        return xp.concatenate((P, fixed), axis=2)


class CEC2011F13(_Dispatch):
    """CEC 2011 F13 (11.3): static economic load dispatch of 6 units."""

    _n_units = 6
    _demand = (1263,)


class CEC2011F14(_Dispatch):
    """CEC 2011 F14 (11.4): static economic load dispatch of 13 units."""

    _n_units = 13
    _demand = (1800,)
    _weights = (1e5, 1e3, 0.0, 0.0)


class CEC2011F15(_Dispatch):
    """CEC 2011 F15 (11.5): static economic load dispatch of 15 units."""

    _n_units = 15
    _demand = (2630,)


class CEC2011F16(_Dispatch):
    """CEC 2011 F16 (11.6): static economic load dispatch of 40 units."""

    _n_units = 40
    _demand = (10500,)
    _weights = (1e5, 1e3, 0.0, 0.0)


class CEC2011F17(_Dispatch):
    """CEC 2011 F17 (11.7): static economic load dispatch of 140 units."""

    _n_units = 140
    _demand = (49342,)
    _weights = (1e7, 1e5, 1e7, 1e5)

    def _capacity(self, P, low, high, xp):
        # The reference code counts the upper violations once per unit
        return 2 * (
            xp.maximum(low - P, 0.0) + self._n_units * xp.maximum(P - high, 0.0)
        )


class _Hydrothermal(_CEC2011):
    """Scheduling of 4 hydro plants and one equivalent thermal unit over 24 hours.

    The variables are the water discharges of the plants, hour by hour.
    """

    _bounds = [5.0, 6.0, 10.0, 13.0] * 24, [15.0, 15.0, 30.0, 25.0] * 24

    # Weight of the violation of the prohibited discharge zones
    _zone_weight = 0.0

    # fmt: off
    _demand = (
        1370, 1390, 1360, 1290, 1290, 1410, 1650, 2000, 2240, 2320, 2230, 2310, 2230,
        2200, 2130, 2070, 2130, 2140, 2240, 2280, 2240, 2120, 1850, 1590,
    )
    _coefficients = (
        (-0.0042, -0.42, 0.030, 0.90, 10.0, -50),
        (-0.0040, -0.30, 0.015, 1.14, 9.5, -70),
        (-0.0016, -0.30, 0.014, 0.55, 5.5, -40),
        (-0.0030, -0.31, 0.027, 1.44, 14.0, -90),
    )
    _inflows = (
        (10, 9, 8, 7, 6, 7, 8, 9, 10, 11, 12, 10, 11, 12, 11, 10, 9, 8, 7, 6, 7, 8, 9,
         10),
        (8, 8, 9, 9, 8, 7, 6, 7, 8, 9, 9, 8, 8, 9, 9, 8, 7, 6, 7, 8, 9, 9, 8, 8),
        (8.1, 8.2, 4, 2, 3, 4, 3, 2, 1, 1, 1, 2, 4, 3, 3, 2, 2, 2, 1, 1, 2, 2, 1, 0),
        (2.8, 2.4, 1.6) + (0,) * 21,
    )
    # fmt: on

    def _evaluate(self, X, xp):
        def constant(values):
            return xp.asarray(values, dtype=X.dtype)

        # Discharges are rounded to four decimals, as the suite requires
        Q = (_round(X * 1e4, xp) / 1e4).reshape(-1, 24, 4)

        # Water released upstream arrives after a delay: plants 1 and 2 feed plant 3
        # (2 and 3 hours) and plant 3 feeds plant 4 (4 hours)
        arrivals = xp.zeros_like(Q)
        arrivals[:, 2:, 2] += Q[:, :-2, 0]
        arrivals[:, 3:, 2] += Q[:, :-3, 1]
        arrivals[:, 4:, 3] += Q[:, :-4, 2]
        change = constant(self._inflows).T + arrivals - Q
        V = constant([100, 80, 170, 120]) + xp.cumsum(change, axis=1)

        c1, c2, c3, c4, c5, c6 = constant(self._coefficients).T
        hydro = c1 * V**2 + c2 * Q**2 + c3 * V * Q + c4 * V + c5 * Q + c6
        hydro = xp.maximum(hydro, 0.0)
        thermal = constant(self._demand) - xp.sum(hydro, axis=2)
        cost = 5000 + 19.2 * thermal + 0.002 * thermal**2

        zones = xp.minimum(Q - constant([8, 7, 22, 16]), constant([9, 8, 27, 18]) - Q)
        discharge = _excess(Q, self._lb[:4], self._ub[:4], xp)
        storage = _excess(
            V, constant([80, 60, 100, 70]), constant([150, 120, 240, 160]), xp
        )
        penalty = (
            2e4 * _excess(hydro, 0.0, 500.0, xp)
            + 1e4 * discharge
            + 1e5 * storage
            + self._zone_weight * xp.maximum(zones, 0.0)
        )
        final = xp.sum(xp.abs(V[:, -1] - constant([120, 70, 170, 140])), axis=1)

        return xp.sum(cost, axis=1) + xp.sum(penalty, axis=(1, 2)) + 1e6 * final


class CEC2011F18(_Hydrothermal):
    """CEC 2011 F18 (11.8): hydrothermal scheduling without prohibited zones."""


class CEC2011F19(_Hydrothermal):
    """CEC 2011 F19 (11.9): hydrothermal scheduling with prohibited discharge zones."""

    _zone_weight = 1e5


class CEC2011F20(_Hydrothermal):
    """CEC 2011 F20 (11.10): hydrothermal scheduling, third case.

    The report adds the valve-point effect and the prohibited zones, but both are
    disabled in the reference code. Hence, it is the same function as F18.
    """
