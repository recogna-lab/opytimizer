"""CEC 2020 real-world constrained suite: mechanical engineering problems (RC15-RC33).

The complete suite has 57 problems from six areas. This module has the 19 problems of
mechanical engineering, which are the classical constrained designs of the literature
(speed reducer, spring, pressure vessel, welded beam, ...).

The functions follow the organizers' reference MATLAB code. Where the code differs from
the technical report, the code is followed and the difference is listed in the docstring
of the problem. Discrete variables are continuous in the search space and rounded inside
of the problem.

The best known values are those of the report, except when they cannot be attained with
the reference code (RC18, RC28 and RC30) or when a better feasible solution was found
with it (RC22 and RC25).

References:
    A. Kumar, G. Wu, M. Z. Ali, R. Mallipeddi, P. N. Suganthan, and S. Das, "A
    test-suite of non-convex constrained optimization problems from the real-world and
    some baseline results," Swarm and Evolutionary Computation, vol. 56, 100693, 2020.
    doi:10.1016/j.swevo.2020.100693

"""

import functools
import math

import numpy as np

from opytimizer.benchmarks._base import _ConstrainedBenchmark
from opytimizer.benchmarks._utils import _round


def _choose(values, index, xp, dtype):
    """Elements of `values` at the (1-based, already rounded) positions `index`."""
    position = xp.clip(index, 1, len(values)).astype(int) - 1

    return xp.asarray(values, dtype=dtype)[position]


class _CEC2020RC(_ConstrainedBenchmark):
    """Base class of the CEC 2020 real-world constrained problems."""


class CEC2020RC15(_CEC2020RC):
    """CEC 2020 RC15: weight minimization of a speed reducer."""

    _bounds = [2.6, 0.7, 17, 7.3, 7.3, 2.9, 5], [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5]
    _best_known_value = 2994.4244658

    def _problem(self, X, xp):
        x1, x2, x3, x4, x5, x6, x7 = X.T

        f = 0.7854 * x1 * x2**2 * (3.3333 * x3**2 + 14.9334 * x3 - 43.0934)
        f = f - 1.508 * x1 * (x6**2 + x7**2) + 7.477 * (x6**3 + x7**3)
        f = f + 0.7854 * (x4 * x6**2 + x5 * x7**2)
        g = [
            27 - x1 * x2**2 * x3,
            397.5 - x1 * x2**2 * x3**2,
            1.93 - x2 * x6**4 * x3 / x4**3,
            1.93 - x2 * x7**4 * x3 / x5**3,
            10 / x6**3 * xp.sqrt(16.91e6 + (745 * x4 / (x2 * x3)) ** 2) - 1100,
            10 / x7**3 * xp.sqrt(157.5e6 + (745 * x5 / (x2 * x3)) ** 2) - 850,
            x2 * x3 - 40,
            5 - x1 / x2,
            x1 / x2 - 12,
            1.5 * x6 - x4 + 1.9,
            1.1 * x7 - x5 + 1.9,
        ]

        return f, g, None


class CEC2020RC16(_CEC2020RC):
    """CEC 2020 RC16: optimal design of an industrial refrigeration system."""

    _bounds = [0.001] * 14, [5.0] * 14
    _best_known_value = 0.032213000814

    def _problem(self, X, xp):
        x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14 = X.T

        f = 63098.88 * x2 * x4 * x12 + 5441.5 * x2**2 * x12
        f = f + 115055.5 * x2**1.664 * x6 + 6172.27 * x2**2 * x6
        f = f + 63098.88 * x1 * x3 * x11 + 5441.5 * x1**2 * x11
        f = f + 115055.5 * x1**1.664 * x5 + 6172.27 * x1**2 * x5
        f = f + 140.53 * x1 * x11 + 281.29 * x3 * x11
        f = f + 70.26 * x1**2 + 281.29 * x1 * x3 + 281.29 * x3**2
        f = f + 14437 * x8**1.8812 * x12**0.3424 * x10 / x14 * x1**2 * x7 / x9
        f = f + 20470.2 * x7**2.893 * x11**0.316 * x1**2
        g11 = 47.136 * x2**0.333 / x10 * x12 - 1.333 * x8 * x13**2.1195
        g11 = g11 + 62.08 * x13**2.1195 * x8**0.2 / (x12 * x10) - 1
        g = [
            1.524 / x7 - 1,
            1.524 / x8 - 1,
            0.07789 * x1 - 2 * x9 / x7 - 1,
            7.05305 / x9 * x1**2 * x10 / (x8 * x2 * x14) - 1,
            0.0833 / x13 * x14 - 1,
            0.04771 * x10 * x8**1.8812 * x12**0.3424 - 1,
            0.0488 * x9 * x7**1.893 * x11**0.316 - 1,
            0.0099 * x1 / x3 - 1,
            0.0193 * x2 / x4 - 1,
            0.0298 * x1 / x5 - 1,
            g11,
            0.056 * x2 / x6 - 1,
            2 / x9 - 1,
            2 / x10 - 1,
            x12 / x11 - 1,
        ]

        return f, g, None


class CEC2020RC17(_CEC2020RC):
    """CEC 2020 RC17: tension/compression spring design (case 1)."""

    _bounds = [0.05, 0.25, 2.0], [2.0, 1.3, 15.0]
    _best_known_value = 0.012665232788

    def _problem(self, X, xp):
        x1, x2, x3 = X.T

        shear = (4 * x2**2 - x1 * x2) / (12566 * (x2 * x1**3 - x1**4))
        g = [
            1 - x2**3 * x3 / (71785 * x1**4),
            shear + 1 / (5108 * x1**2) - 1,
            1 - 140.45 * x1 / (x2**2 * x3),
            (x1 + x2) / 1.5 - 1,
        ]

        return x1**2 * x2 * (x3 + 2), g, None


class CEC2020RC18(_CEC2020RC):
    """CEC 2020 RC18: pressure vessel design.

    The thicknesses are multiples of 0.0625, as in the reference code. The value
    published in the report (5885.33) ignores this restriction.
    """

    _bounds = [0.51, 0.51, 10, 10], [99.49, 99.49, 200, 200]
    _best_known_value = 6059.7143350

    def _problem(self, X, xp):
        x1, x2, x3, x4 = X.T
        x1, x2 = 0.0625 * _round(x1, xp), 0.0625 * _round(x2, xp)

        f = 0.6224 * x1 * x3 * x4 + 1.7781 * x2 * x3**2
        f = f + 3.1661 * x1**2 * x4 + 19.84 * x1**2 * x3
        g = [
            0.0193 * x3 - x1,
            0.00954 * x3 - x2,
            1296000 - math.pi * x3**2 * x4 - 4 / 3 * math.pi * x3**3,
            x4 - 240,
        ]

        return f, g, None


class CEC2020RC19(_CEC2020RC):
    """CEC 2020 RC19: welded beam design."""

    _bounds = [0.125, 0.1, 0.1, 0.1], [2, 10, 10, 2]
    _best_known_value = 1.6702177263

    def _problem(self, X, xp):
        x1, x2, x3, x4 = X.T
        P, L, E, G = 6000.0, 14.0, 30e6, 12e6

        f = 1.10471 * x1**2 * x2 + 0.04811 * x3 * x4 * (14 + x2)
        P_c = 4.013 * E * xp.sqrt(x3**2 * x4**6 / 30) / L**2
        P_c = P_c * (1 - x3 / (2 * L) * math.sqrt(E / (4 * G)))
        sigma = 6 * P * L / (x4 * x3**2)
        delta = 6 * P * L**3 / (E * x3**2 * x4)
        J = 2 * math.sqrt(2) * x1 * x2 * (x2**2 / 4 + (x1 + x3) ** 2 / 4)
        R = xp.sqrt(x2**2 / 4 + (x1 + x3) ** 2 / 4)
        tau_1 = P / (math.sqrt(2) * x1 * x2)
        tau_2 = P * (L + x2 / 2) * R / J
        tau = xp.sqrt(tau_1**2 + tau_1 * tau_2 * x2 / R + tau_2**2)

        return f, [tau - 13600, sigma - 30000, x1 - x4, delta - 0.25, P - P_c], None


class CEC2020RC20(_CEC2020RC):
    """CEC 2020 RC20: three-bar truss design."""

    _bounds = [0.0, 0.0], [1.0, 1.0]
    _best_known_value = 263.89584338

    def _problem(self, X, xp):
        x1, x2 = X.T
        r2 = math.sqrt(2)

        denominator = r2 * x1**2 + 2 * x1 * x2
        g = [
            2 * (r2 * x1 + x2) / denominator - 2,
            2 * x2 / denominator - 2,
            2 / (r2 * x2 + x1) - 2,
        ]

        return 100 * (2 * r2 * x1 + x2), g, None


class CEC2020RC21(_CEC2020RC):
    """CEC 2020 RC21: multiple disk clutch brake design.

    The variables are continuous, and the sliding velocity uses the expression of the
    reference code.
    """

    _bounds = [60, 90, 1, 0, 2], [80, 110, 3, 1000, 9]
    _best_known_value = 0.23524245790

    def _problem(self, X, xp):
        x1, x2, x3, x4, x5 = X.T
        cubes, squares = x2**3 - x1**3, x2**2 - x1**2

        velocity = math.pi * 250 / 30 * 2 / 3 * cubes / (x2**2 * x1**2)
        pressure = x4 / (math.pi * squares)
        torque = 2 / 3 * 0.6 * x4 * x5 * cubes / squares
        time = 55 * math.pi * 250 / 30 / (torque + 3)
        g = [
            x1 - x2 + 20,
            (x5 + 1) * (x3 + 0.5) - 30,
            pressure - 1,
            pressure * velocity - 10,
            velocity - 10,
            time - 15,
            1.5 * 40 - torque,
            -time,
        ]

        return math.pi * squares * x3 * (x5 + 1) * 0.0000078, g, None


class CEC2020RC22(_CEC2020RC):
    """CEC 2020 RC22: planetary gear train design."""

    _bounds = (
        [16.51, 13.51, 13.51, 16.51, 13.51, 47.51, 0.51, 0.51, 0.51],
        [96.49, 54.49, 51.49, 46.49, 51.49, 124.49, 3.49, 6.49, 6.49],
    )
    _best_known_value = 0.52558865971

    def _problem(self, X, xp):
        X = _round(xp.abs(X), xp)
        N1, N2, N3, N4, N5, N6 = X[:, :6].T
        p = _choose([3, 4, 5], X[:, 6], xp, X.dtype)
        modules = [1.75, 2, 2.25, 2.5, 2.75, 3.0]
        m1 = _choose(modules, X[:, 7], xp, X.dtype)
        m2 = _choose(modules, X[:, 8], xp, X.dtype)

        i1 = N6 / N4
        i2 = N6 * (N1 * N3 + N2 * N4) / (N1 * N3 * (N6 - N4))
        i_r = -N2 * N6 / (N1 * N3)
        f = xp.maximum(xp.maximum(i1 - 3.11, i2 - 1.84), i_r + 3.11)

        # Distances between the centers of the gears; an impossible triangle makes
        # `beta`, and then the constraint, undefined
        a, b = N6 - N3, N4 + N5
        beta = xp.arccos((a**2 + b**2 - (N3 + N5) ** 2) / (2 * a * b))
        g8 = (N3 + N5 + 2.5) ** 2 - a**2 - b**2
        g8 = g8 + 2 * a * b * xp.cos(2 * math.pi / p - beta)
        sine = xp.sin(math.pi / p)
        g = [
            m2 * (N6 + 2.5) - 220,
            m1 * (N1 + N2) + m1 * (N2 + 2) - 220,
            m2 * (N4 + N5) + m2 * (N5 + 2) - 220,
            xp.abs(m1 * (N1 + N2) - m2 * (N6 - N3)) - m1 - m2,
            N2 + 2.5 - (N1 + N2) * sine,
            N3 + 2.5 - (N6 - N3) * sine,
            N5 + 2.5 - (N4 + N5) * sine,
            g8,
            2 * N3 + N4 + 5 - N6,
            N4 + 2 * N5 + 5 - N6,
        ]

        return f, g, [xp.fmod(N6 - N4, p)]


class CEC2020RC23(_CEC2020RC):
    """CEC 2020 RC23: step-cone pulley design."""

    _bounds = [0.0] * 5, [60, 60, 90, 90, 90]
    _best_known_value = 16.069868725

    def _problem(self, X, xp):
        d, w = X[:, :4] * 1e-3, X[:, 4] * 1e-3
        N = xp.asarray([750, 450, 250, 150], dtype=X.dtype)
        r = N / 350
        a, mu = 3, 0.35

        f = 7200 * w * math.pi / 4 * xp.sum(d**2 * (1 + r**2), axis=1)
        C = math.pi * d / 2 * (1 + r) + (r - 1) ** 2 * d**2 / (4 * a) + 2 * a
        R = xp.exp(mu * (math.pi - 2 * xp.arcsin((r - 1) * d / (2 * a))))
        P = 1.75e6 * 8e-3 * w[:, None] * (1 - 1 / R) * math.pi * d * N / 60

        return (
            f,
            xp.concatenate((2 - R, 0.75 * 745.6998 - P), axis=1),
            C[:, :1] - C[:, 1:],
        )


def _arccos(x, xp):
    """Inverse cosine that is complex outside of [-1, 1], as in MATLAB."""
    real = xp.arccos(xp.clip(x, -1.0, 1.0))
    imaginary = xp.sign(x) * xp.arccosh(xp.maximum(xp.abs(x), 1.0))

    return real + 1j * imaginary


def _fminbnd(function, low, high, xp, tolerance=1e-4):
    """Batched version of `fminbnd` (golden section with parabolic interpolation).

    It is a local search, so the value of RC24 depends on the points that it visits.

    Args:
        function: Callable mapping points of shape (N,) to their values.
        low: Lower limits of shape (N,).
        high: Upper limits of shape (N,).
        xp: Array module (numpy / cupy).
        tolerance: Tolerance of the points.

    Returns:
        (Any): Points found, of shape (N,).

    """

    golden = 0.5 * (3 - math.sqrt(5))
    precision = math.sqrt(float(xp.finfo(low.dtype).eps))

    # Best, second best and previous second best points
    x = w = v = low + golden * (high - low)
    fx = fw = fv = function(x)
    step = previous = xp.zeros_like(x)

    for _ in range(500):
        middle = 0.5 * (low + high)
        tol = precision * xp.abs(x) + tolerance / 3
        active = xp.abs(x - middle) > 2 * tol - 0.5 * (high - low)
        if not bool(active.any()):
            break

        # Minimum of the parabola that passes through the three points
        r = (x - w) * (fx - fv)
        q = (x - v) * (fx - fw)
        p = (x - v) * q - (x - w) * r
        q = 2 * (q - r)
        p, q = xp.where(q > 0, -p, p), xp.abs(q)
        fit = xp.abs(previous) > tol
        valid = xp.abs(p) < xp.abs(0.5 * q * previous)
        valid = fit & valid & (p > q * (low - x)) & (p < q * (high - x))
        parabolic = p / xp.where(valid, q, 1.0)
        near = xp.minimum(x + parabolic - low, high - x - parabolic) < 2 * tol
        parabolic = xp.where(near, xp.where(middle >= x, tol, -tol), parabolic)

        # Golden section of the largest side
        side = xp.where(x >= middle, low - x, high - x)
        previous = xp.where(valid, step, side)
        step = xp.where(valid, parabolic, golden * side)
        length = xp.maximum(xp.abs(step), tol)
        u = xp.where(active, x + xp.where(step >= 0, length, -length), x)
        fu = function(u)

        better = active & (fu <= fx)
        worse = active & ~better
        low = xp.where(better & (u >= x), x, xp.where(worse & (u < x), u, low))
        high = xp.where(better & (u < x), x, xp.where(worse & (u >= x), u, high))
        second = worse & ((fu <= fw) | (w == x))
        third = worse & ~second & ((fu <= fv) | (v == x) | (v == w))
        v = xp.where(better | second, w, xp.where(third, u, v))
        fv = xp.where(better | second, fw, xp.where(third, fu, fv))
        w = xp.where(better, x, xp.where(second, u, w))
        fw = xp.where(better, fx, xp.where(second, fu, fw))
        x, fx = xp.where(better, u, x), xp.where(better, fu, fx)

    return x


class CEC2020RC24(_CEC2020RC):
    """CEC 2020 RC24: robot gripper design.

    The extreme gripping forces are found by the same local search as the reference
    code, which may not reach the global extremes.
    """

    _bounds = [10, 10, 100, 0, 10, 100, 1], [150, 150, 200, 50, 150, 300, 3.14]
    _best_known_value = 2.5287918415

    _z_max = 99.9999

    def _problem(self, X, xp):
        a, b, c, e, f, l, delta = X.T

        def angles(s):
            reach = xp.sqrt(s**2 + e**2)
            alpha = _arccos((a**2 + reach**2 - b**2) / (2 * a * reach), xp)
            beta = _arccos((b**2 + reach**2 - a**2) / (2 * b * reach), xp)
            return alpha + xp.arctan(e / s), beta - xp.arctan(e / s)

        def force(z):
            alpha, beta = angles(l - z)
            return 100 * b * xp.sin(alpha + beta) / (2 * c * xp.cos(alpha))

        low, high = xp.zeros_like(l), xp.full_like(l, self._z_max)
        largest = force(_fminbnd(lambda z: -force(z).real, low, high, xp))
        smallest = force(_fminbnd(lambda z: force(z).real, low, high, xp))

        # Mechanisms that cannot reach a displacement have complex values
        def real(value, *others):
            undefined = xp.stack([v.imag != 0 for v in (value, *others)]).any(axis=0)
            return xp.where(undefined, 1e4, value.real)

        closed, opened = (
            2 * (e + f + c * xp.sin(angles(s)[1] + delta)) for s in (l - self._z_max, l)
        )
        g = [
            real(closed - 50),
            real(-closed),
            real(100 - opened),
            real(opened - 150),
            l**2 + e**2 - (a + b) ** 2,
            b**2 - (a - e) ** 2 - (l - self._z_max) ** 2,
            self._z_max - l,
        ]

        return real(largest - smallest, largest, smallest), g, None


class CEC2020RC25(_CEC2020RC):
    """CEC 2020 RC25: hydrostatic thrust bearing design."""

    _bounds = [1, 1, 1e-6, 1], [16, 16, 16e-6, 16]
    _best_known_value = 1616.1197651

    def _problem(self, X, xp):
        R, R_o, mu, Q = X.T
        gamma = 0.0307

        P = (xp.log10(xp.log10(8.122e6 * mu + 0.8)) - 10.04) / -3.55
        temperature = 2 * (10**P - 560)
        E_f = 9336 * Q * gamma * 0.5 * temperature
        h = (2 * math.pi * 750 / 60) ** 2 * 2 * math.pi * mu / E_f
        h = h * (R**4 / 4 - R_o**4 / 4) - 1e-5
        P_o = 6 * mu * Q / (math.pi * h**3) * xp.log(R / R_o)
        W = math.pi * P_o / 2 * (R**2 - R_o**2) / (xp.log(R / R_o) - 1e-5)
        g = [
            101000 - W,
            P_o - 1000,
            temperature - 50,
            0.001 - h,
            R_o - R,
            gamma / (386.4 * P_o) * (Q / (2 * math.pi * R * h)) - 0.001,
            W / (math.pi * (R**2 - R_o**2) + 1e-5) - 5000,
        ]

        return (Q * P_o / 0.7 + E_f) / 12, g, None


class CEC2020RC26(_CEC2020RC):
    """CEC 2020 RC26: four-stage gear box design.

    As in the reference code, two of the constraints that relate the thickness and the
    number of teeth use the pinions of the previous stage.
    """

    _bounds = [6.51] * 8 + [0.51] * 14, [76.49] * 8 + [4.49] * 4 + [9.49] * 10
    _best_known_value = 35.359231973

    def _problem(self, X, xp):
        X = _round(X, xp)

        # Rows are solutions and columns are the four stages
        N_p, N_g = X[:, 0:8:2], X[:, 1:8:2]
        b = _choose([3.175, 5.715, 8.255, 12.7], X[:, 8:12], xp, X.dtype)
        positions = _choose([12.7 * i for i in range(1, 10)], X[:, 12:], xp, X.dtype)
        x_p, x_g = positions[:, 0:1], positions[:, 1:5]
        y_p, y_g = positions[:, 5:6], positions[:, 6:10]

        total = N_p + N_g
        c = xp.sqrt((x_g - x_p) ** 2 + (y_g - y_p) ** 2)
        f = xp.sum(b * c**2 * (N_p**2 + N_g**2) / total**2, axis=1)

        # Speed ratio accumulated before each stage
        ratio = xp.cumprod(N_g / N_p, axis=1)
        ratio = xp.concatenate((xp.ones_like(ratio[:, :1]), ratio[:, :-1]), axis=1)

        phi = 20 * math.pi / 180
        load = 366000 * ratio / (math.pi * 5000) + 2 * c * N_p / total
        bending = 2090 * 0.2 / (0.0167 * 55.9 * 1.5 * 1.6)
        pitting = (3290 / 464) ** 2 * math.sin(phi) * math.cos(phi)
        pitting = pitting / (0.0334 * 55.9 * 1.5 * 1.6)

        def contact(N):
            return N * xp.sqrt(math.sin(phi) ** 2 / 4 + 1 / N + 1 / N**2)

        # Position of the pinion and of the gear of each stage
        x_first = xp.concatenate((x_p, x_g[:, 1:]), axis=1)
        y_first = xp.concatenate((y_p, y_g[:, 1:]), axis=1)
        pinion, gear = (N_p + 2) * c / total, (N_g + 2) * c / total

        blocks = [
            load * total**2 / (4 * b * c**2 * N_p) - bending,
            load * total**3 / (4 * b * c**2 * N_g * N_p**2) - pitting,
            1.4 * math.pi * math.cos(phi)
            - contact(N_p)
            - contact(N_g)
            + math.sin(phi) * total / 2,
            25.4 - 2 * c * N_p / total,
            25.4 - 2 * c * N_g / total,
            x_first + pinion - 127,
            pinion - x_first,
            y_first + pinion - 127,
            pinion - y_first,
            x_g + gear - 127,
            gear - x_g,
            y_g + gear - 127,
            gear - y_g,
        ]

        # The number of teeth is bounded according to the thickness of the gears
        thickness = [3.175, 5.715, 8.255, 12.7]
        factors = [b - t for t in thickness]
        previous = N_p + N_g
        previous[:, 2:] = N_p[:, 1:3] + N_g[:, 2:]
        for k, (lower, upper) in enumerate(
            ((0.945, 1.812), (0.646, 0.945), (0.504, 0.646), (0.0, 0.504))
        ):
            others = [factor for i, factor in enumerate(factors) if i != k]
            product = (-1) ** (k + 1) * others[0] * others[1] * others[2]
            teeth = previous if k == 2 else total
            blocks.insert(13 + k, (lower * c - total) * product)
            blocks.append((teeth - upper * c) * product)

        speed = 5000 * xp.prod(N_p, axis=1) / xp.prod(N_g, axis=1)
        g = xp.concatenate((*blocks, xp.stack((245 - speed, speed - 255), 1)), axis=1)

        # Overlapping gears have no distance between centers
        return math.pi / 1000 * f, xp.where(xp.isinf(g), 1e6, g), None


@functools.lru_cache(maxsize=None)
def _truss_matrices():
    """Matrices of the 10-bar truss for a unit area of each bar.

    Returns:
        (Tuple[np.ndarray, np.ndarray, np.ndarray]): Stiffness and mass matrices, of
            shape (10, 8, 8) after removing the supports, and mass per area (10,).

    """

    E, rho, size = 6.98e10, 2770.0, 9.144
    nodes = size * np.array([[2, 1], [2, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
    first = np.array([3, 1, 4, 2, 3, 1, 4, 3, 2, 1]) - 1
    second = np.array([5, 3, 6, 4, 4, 2, 5, 6, 3, 4]) - 1

    stiffness, mass = np.zeros((10, 12, 12)), np.zeros((10, 12, 12))
    lengths = np.linalg.norm(nodes[second] - nodes[first], axis=1)
    for bar, (i, j, length) in enumerate(zip(first, second, lengths)):
        cosines = (nodes[j] - nodes[i]) / length
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        direction = np.concatenate((cosines, -cosines))
        block = np.ix_([bar], dofs, dofs)
        stiffness[block] += E / length * np.outer(direction, direction)
        consistent = np.kron(np.array([[2, 1], [1, 2]]), np.eye(2)) / 6
        mass[block] += rho * length * consistent

    return stiffness[:, :8, :8], mass[:, :8, :8], rho * lengths


class CEC2020RC27(_CEC2020RC):
    """CEC 2020 RC27: 10-bar truss design with frequency constraints."""

    _bounds = [0.645e-4] * 10, [50e-4] * 10
    _best_known_value = 524.45076066

    def _problem(self, X, xp):
        K, M, mass = (xp.asarray(m, dtype=X.dtype) for m in _truss_matrices())

        stiffness = xp.einsum("nb,bij->nij", X, K)
        inertia = xp.einsum("nb,bij->nij", X, M) + 454 * xp.eye(8, dtype=X.dtype)

        # Generalized eigenproblem reduced by the Cholesky factor of the mass
        inverse = xp.linalg.inv(xp.linalg.cholesky(inertia))
        reduced = inverse @ stiffness @ xp.swapaxes(inverse, 1, 2)
        squared = xp.linalg.eigvalsh(reduced)[:, :3]
        frequencies = xp.sqrt(xp.maximum(squared, 1e-12)) / (2 * math.pi)
        limits = xp.asarray([7, 15, 20], dtype=X.dtype)

        return X @ mass, limits / frequencies - 1, None


class CEC2020RC28(_CEC2020RC):
    """CEC 2020 RC28: rolling element bearing design.

    The reference code minimizes the dynamic load capacity, which is maximized in the
    original problem.
    """

    _bounds = (
        [125, 10.5, 4.51, 0.515, 0.515, 0.4, 0.6, 0.3, 0.02, 0.6],
        [150, 31.5, 50.49, 0.6, 0.6, 0.5, 0.7, 0.4, 0.1, 0.85],
    )
    _best_known_value = 16958.202287

    def _problem(self, X, xp):
        D_m, D_b, Z, f_i, f_o, K_min, K_max, eps, e, chi = X.T
        Z = _round(Z, xp)
        D, d, B_w = 160, 90, 30

        T = D - d - 2 * D_b
        u, v = (D - d) / 2 - 0.75 * T, D / 2 - T / 4 - D_b
        cosine = (u**2 + v**2 - (d / 2 + T / 4) ** 2) / (2 * u * v)
        phi = 2 * math.pi - 2 * xp.arccos(cosine)

        gamma = D_b / D_m
        ratio = ((1 - gamma) / (1 + gamma)) ** 1.72
        ratio = ratio * (f_i * (2 * f_o - 1) / (f_o * (2 * f_i - 1))) ** 0.41
        f_c = 37.91 * (1 + (1.04 * ratio) ** (10 / 3)) ** -0.3
        f_c = f_c * gamma**0.3 * (1 - gamma) ** 1.39 / (1 + gamma) ** (1 / 3)
        f_c = f_c * (2 * f_i / (2 * f_i - 1)) ** 0.41
        size = xp.where(D_b > 25.4, 3.647 * D_b**1.4, D_b**1.8)
        g = [
            Z - 1 - phi / (2 * xp.arcsin(D_b / D_m)),
            K_min * (D - d) - 2 * D_b,
            2 * D_b - K_max * (D - d),
            chi * B_w - D_b,
            (D + d) / 2 - D_m,
            D_m - (0.5 + e) * (D + d),
            eps * D_b - 0.5 * (D - D_m - D_b),
            0.515 - f_i,
            0.515 - f_o,
        ]

        return f_c * Z ** (2 / 3) * size, g, None


class CEC2020RC29(_CEC2020RC):
    """CEC 2020 RC29: gas transmission compressor design."""

    _bounds = [20, 1, 20, 0.1], [50, 10, 50, 60]
    _best_known_value = 2964895.4173

    def _problem(self, X, xp):
        x1, x2, x3, x4 = X.T

        f = 8.61e5 * xp.sqrt(x1 / x4) * x2 * x3 ** (-2 / 3) + 3.69e4 * x3
        f = f + 7.72e8 / x1 * x2**0.219 - 765.43e6 / x1

        return f, [x4 / x2**2 + 1 / x2**2 - 1], None


class CEC2020RC30(_CEC2020RC):
    """CEC 2020 RC30: tension/compression spring design (case 2).

    The table of wire diameters of the reference code is kept, in which the 25th value
    is 0.0105.
    """

    _bounds = [0.51, 0.6, 0.51], [70.49, 3, 42.49]
    _best_known_value = 2.6585591660

    # fmt: off
    _diameters = (
        0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162, 0.0173,
        0.018, 0.020, 0.023, 0.025, 0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063,
        0.072, 0.080, 0.092, 0.0105, 0.120, 0.135, 0.148, 0.162, 0.177, 0.192, 0.207,
        0.225, 0.244, 0.263, 0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.500,
    )
    # fmt: on

    def _problem(self, X, xp):
        x1, x2 = _round(X[:, 0], xp), X[:, 1]
        x3 = _choose(self._diameters, _round(X[:, 2], xp), xp, X.dtype)

        c_f = (4 * x2 / x3 - 1) / (4 * x2 / x3 - 4) + 0.615 * x3 / x2
        K = 11.5e6 * x3**4 / (8 * x1 * x2**3)
        l_f = 1000 / K + 1.05 * (x1 + 2) * x3
        sigma_p = 300 / K
        g = [
            8000 * c_f * x2 / (math.pi * x3**3) - 189000,
            l_f - 14,
            0.2 - x3,
            x2 - 3,
            3 - x2 / x3,
            sigma_p - 6,
            sigma_p + 700 / K + 1.05 * (x1 + 2) * x3 - l_f,
            1.25 - 700 / K,
        ]

        return math.pi**2 * x2 * x3**2 * (x1 + 2) / 4, g, None


class CEC2020RC31(_CEC2020RC):
    """CEC 2020 RC31: gear train design.

    The numbers of teeth are continuous and unconstrained, as in the reference code.
    """

    _bounds = [12.0] * 4, [60.0] * 4
    _best_known_value = 0.0

    def _problem(self, X, xp):
        x1, x2, x3, x4 = X.T

        return (1 / 6.931 - x1 * x2 / (x3 * x4)) ** 2, None, None


class CEC2020RC32(_CEC2020RC):
    """CEC 2020 RC32: Himmelblau's constrained problem."""

    _bounds = [78, 33, 27, 27, 27], [102, 45, 45, 45, 45]
    _best_known_value = -30665.538672

    def _problem(self, X, xp):
        x1, x2, x3, x4, x5 = X.T

        f = 5.3578547 * x3**2 + 0.8356891 * x1 * x5 + 37.293239 * x1 - 40792.141
        g1 = 85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 0.0022053 * x3 * x5
        g2 = 80.51249 + 0.0071317 * x2 * x5 + 0.0029955 * x1 * x2 + 0.0021813 * x3**2
        g3 = 9.300961 + 0.0047026 * x3 * x5 + 0.0012547 * x1 * x3 + 0.0019085 * x3 * x4

        return f, [g1 - 92, -g1, g2 - 110, 90 - g2, g3 - 25, 20 - g3], None


@functools.lru_cache(maxsize=None)
def _topology_data():
    """Finite element model of RC33, with 3 x 10 square elements.

    Returns:
        (Tuple[np.ndarray, ...]): Stiffness matrix of an element (8, 8), degrees of
            freedom of each element (30, 8), weights of the sensitivity filter (30, 30)
            and contribution of each element to the free degrees of freedom of the
            structure (30, 66, 66). Elements are ordered by columns.

    """

    E, nu = 2.06e8, 0.3
    # fmt: off
    k = np.array([
        1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8,
    ])
    order = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 8, 7, 6, 5, 4, 3], [3, 8, 1, 6, 7, 4, 5, 2],
        [4, 7, 6, 1, 8, 3, 2, 5], [5, 6, 7, 8, 1, 2, 3, 4], [6, 5, 4, 3, 2, 1, 8, 7],
        [7, 4, 5, 2, 3, 8, 1, 6], [8, 3, 2, 5, 4, 7, 6, 1],
    ])
    # fmt: on

    column, row = np.divmod(np.arange(30), 10)
    upper_left = 11 * column + row
    corners = upper_left[:, None] + np.array([0, 11, 12, 1])
    dofs = np.stack((2 * corners, 2 * corners + 1), axis=2).reshape(30, 8)
    distance = np.hypot(column[:, None] - column, row[:, None] - row)

    element = E / (1 - nu**2) * k[order - 1]

    # The first 22 degrees of freedom are fixed, so only the others are assembled
    assembly = np.zeros((30, 66, 66))
    for i, d in enumerate(dofs):
        free = d >= 22
        rows = d[free] - 22
        assembly[np.ix_([i], rows, rows)] += element[np.ix_(free, free)]

    return element, dofs, np.maximum(1.5 - distance, 0.0), assembly


class CEC2020RC33(_CEC2020RC):
    """CEC 2020 RC33: topology optimization of a plate with 30 elements.

    The constraints are the filtered sensitivities of the compliance, as in the
    reference code. They are always satisfied.
    """

    _bounds = [0.001] * 30, [1.0] * 30
    _best_known_value = 2.6393464970

    def _problem(self, X, xp):
        element, dofs, weights, assembly = _topology_data()
        n_free = assembly.shape[1]

        assembly = xp.asarray(assembly.reshape(30, -1), dtype=X.dtype)
        stiffness = (X**3 @ assembly).reshape(-1, n_free, n_free)

        load = xp.zeros((X.shape[0], n_free, 1), dtype=X.dtype)
        load[:, -1] = -10000
        free = xp.linalg.solve(stiffness, load)[:, :, 0]
        fixed = xp.zeros((X.shape[0], 22), dtype=X.dtype)
        displacements = xp.concatenate((fixed, free), axis=1)[:, xp.asarray(dofs)]

        element = xp.asarray(element, dtype=X.dtype)
        energy = xp.einsum("nei,ij,nej->ne", displacements, element, displacements)
        weights = xp.asarray(weights, dtype=X.dtype)
        sensitivity = (
            (X * -3 * X**2 * energy) @ weights / (X * xp.sum(weights, axis=1))
        )

        return xp.sum(X**3 * energy, axis=1), sensitivity, None
