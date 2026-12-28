"""RE suite of real-world multi-objective problems (RE21-RE91).

The first digit of each name is the number of objectives and the second one is its
index: RE24 is the fourth bi-objective problem (RE2-2-4 in the paper). Problems that
were originally constrained have the sum of the constraint violations as their last
objective. The functions follow the authors' reference code, including the bug fixes
made after the publication of the paper.

The Pareto fronts are unknown. `pareto_front` returns the approximations provided by
the authors, which are distributed under the MIT license (see `data/re/LICENSE.txt`).

References:
    R. Tanabe and H. Ishibuchi, "An easy-to-use real-world multi-objective
    optimization problem suite," Applied Soft Computing, vol. 89, 106078, 2020.
    doi:10.1016/j.asoc.2020.106078

"""

import functools
import math
from abc import abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np

from opytimizer.benchmarks._base import _MultiObjectiveBenchmark
from opytimizer.benchmarks._utils import _farthest_points
from opytimizer.core.environment import Environment

_FRONTS = Path(__file__).resolve().parents[1] / "data" / "re" / "pareto_fronts.npz"

# Areas of the reinforcing bars of RE22. The values 3 and 10 are kept as
# in the reference code, whose fronts were computed with them
# fmt: off
_REINFORCEMENT_AREAS = [
    0.20, 0.31, 0.40, 0.44, 0.60, 0.62, 0.79, 0.80, 0.88, 0.93, 1.0, 1.20, 1.24, 1.32,
    1.40, 1.55, 1.58, 1.60, 1.76, 1.80, 1.86, 2.0, 2.17, 2.20, 2.37, 2.40, 2.48, 2.60,
    2.64, 2.79, 2.80, 3.0, 3.08, 3, 10, 3.16, 3.41, 3.52, 3.60, 3.72, 3.95, 3.96, 4.0,
    4.03, 4.20, 4.34, 4.40, 4.65, 4.74, 4.80, 4.84, 5.0, 5.28, 5.40, 5.53, 5.72, 6.0,
    6.16, 6.32, 6.60, 7.11, 7.20, 7.80, 7.90, 8.0, 8.40, 8.69, 9.0, 9.48, 10.27, 11.0,
    11.06, 11.85, 12.0, 13.0, 14.0, 15.0,
]

# Standard wire diameters of the coil spring of RE25
_WIRE_DIAMETERS = [
    0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162, 0.0173, 0.018,
    0.02, 0.023, 0.025, 0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063, 0.072, 0.08,
    0.092, 0.105, 0.12, 0.135, 0.148, 0.162, 0.177, 0.192, 0.207, 0.225, 0.244, 0.263,
    0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.5,
]
# fmt: on


@functools.lru_cache(maxsize=None)
def _load_front(name: str) -> np.ndarray:
    """Reads the approximated Pareto front of a problem."""
    with np.load(_FRONTS) as data:
        return data[name]


def _nearest(x, values, xp):
    """Replaces each element of `x` by the closest allowed value."""
    values = xp.asarray(values, dtype=x.dtype)

    return values[xp.argmin(xp.abs(values[None, :] - x[:, None]), axis=1)]


def _violation(g, xp):
    """Sum of the violations of the constraints g >= 0."""
    return xp.sum(xp.maximum(-xp.stack(g, axis=1), 0.0), axis=1)


class _RE(_MultiObjectiveBenchmark):
    """Base class of the RE problems."""

    _n_objectives = 2
    _bounds = ()

    def __init__(self, env: Optional[Environment] = None) -> None:
        """Initialization method.

        Args:
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        lb, ub = self._bounds

        super().__init__(len(lb), self._n_objectives, lb, ub, env)

    def _evaluate(self, X, xp):
        return xp.stack(self._objectives(X.T, xp), axis=1)

    @abstractmethod
    def _objectives(self, x, xp):
        """Objectives, given the variables as rows of shape (N,)."""

    def _pareto_front(self, n_points):
        return _farthest_points(_load_front(self.name), n_points)


class RE21(_RE):
    """RE21: four bar truss design (structural volume and joint displacement)."""

    _bounds = [1.0, math.sqrt(2.0), math.sqrt(2.0), 1.0], [3.0] * 4

    def _objectives(self, x, xp):
        x1, x2, x3, x4 = x
        F, E, L = 10.0, 2e5, 200.0
        r2 = math.sqrt(2.0)

        f1 = L * (2 * x1 + r2 * x2 + xp.sqrt(x3) + x4)
        f2 = F * L / E * (2 / x1 + 2 * r2 / x2 - 2 * r2 / x3 + 2 / x4)

        return f1, f2


class RE22(_RE):
    """RE22: reinforced concrete beam design (cost and constraint violation)."""

    _bounds = [0.2, 0.0, 0.0], [15.0, 20.0, 40.0]

    def _objectives(self, x, xp):
        x1, x2, x3 = _nearest(x[0], _REINFORCEMENT_AREAS, xp), x[1], x[2]

        # A beam of zero width is infinitely infeasible
        with np.errstate(divide="ignore", invalid="ignore"):
            g = [x1 * x3 - 7.735 * x1**2 / x2 - 180, 4 - x3 / x2]
            f2 = xp.nan_to_num(_violation(g, xp), nan=np.inf, posinf=np.inf)

        return 29.4 * x1 + 0.6 * x2 * x3, f2


class RE23(_RE):
    """RE23: pressure vessel design (cost and constraint violation)."""

    _bounds = [1.0, 1.0, 10.0, 10.0], [100.0, 100.0, 200.0, 240.0]

    def _objectives(self, x, xp):
        x1, x2, x3, x4 = 0.0625 * xp.round(x[0]), 0.0625 * xp.round(x[1]), x[2], x[3]

        f1 = 0.6224 * x1 * x3 * x4 + 1.7781 * x2 * x3**2
        f1 = f1 + 3.1661 * x1**2 * x4 + 19.84 * x1**2 * x3
        g = [
            x1 - 0.0193 * x3,
            x2 - 0.00954 * x3,
            math.pi * x3**2 * x4 + 4 / 3 * math.pi * x3**3 - 1296000,
        ]

        return f1, _violation(g, xp)


class RE24(_RE):
    """RE24: hatch cover design (weight and constraint violation)."""

    _bounds = [0.5, 0.5], [4.0, 50.0]

    def _objectives(self, x, xp):
        x1, x2 = x
        E = 700000.0

        sigma_k = E * x1**2 / 100
        sigma_b = 4500 / (x1 * x2)
        tau = 1800 / x2
        delta = 56.2 * 10000 / (E * x1 * x2**2)
        g = [1 - sigma_b / 700, 1 - tau / 450, 1 - delta / 1.5, 1 - sigma_b / sigma_k]

        return x1 + 120 * x2, _violation(g, xp)


class RE25(_RE):
    """RE25: coil compression spring design (volume and constraint violation)."""

    _bounds = [1.0, 0.6, 0.09], [70.0, 3.0, 0.5]

    def _objectives(self, x, xp):
        x1, x2, x3 = xp.round(x[0]), x[1], _nearest(x[2], _WIRE_DIAMETERS, xp)
        F_max, S, G, F_p = 1000.0, 189000.0, 11.5e6, 300.0

        C_f = (4 * x2 / x3 - 1) / (4 * x2 / x3 - 4) + 0.615 * x3 / x2
        K = G * x3**4 / (8 * x1 * x2**3)
        l_f = F_max / K + 1.05 * (x1 + 2) * x3
        sigma_p = F_p / K
        g = [
            S - 8 * C_f * F_max * x2 / (math.pi * x3**3),
            14 - l_f,
            x2 / x3 - 3,
            6 - sigma_p,
            l_f - sigma_p - (F_max - F_p) / K - 1.05 * (x1 + 2) * x3,
            1.25 - (F_max - F_p) / K,
        ]

        return math.pi**2 * x2 * x3**2 * (x1 + 2) / 4, _violation(g, xp)


class RE31(_RE):
    """RE31: two bar truss design (volume, stress and constraint violation)."""

    _n_objectives = 3
    _bounds = [1e-5, 1e-5, 1.0], [100.0, 100.0, 3.0]

    def _objectives(self, x, xp):
        x1, x2, x3 = x

        f1 = x1 * xp.sqrt(16 + x3**2) + x2 * xp.sqrt(1 + x3**2)
        f2 = 20 * xp.sqrt(16 + x3**2) / (x1 * x3)
        g = [0.1 - f1, 1e5 - f2, 1e5 - 80 * xp.sqrt(1 + x3**2) / (x3 * x2)]

        return f1, f2, _violation(g, xp)


class RE32(_RE):
    """RE32: welded beam design (cost, end deflection and constraint violation)."""

    _n_objectives = 3
    _bounds = [0.125, 0.1, 0.1, 0.125], [5.0, 10.0, 10.0, 5.0]

    def _objectives(self, x, xp):
        x1, x2, x3, x4 = x
        P, L, E, G = 6000.0, 14.0, 30e6, 12e6

        f1 = 1.10471 * x1**2 * x2 + 0.04811 * x3 * x4 * (14 + x2)
        f2 = 4 * P * L**3 / (E * x4 * x3**3)

        M = P * (L + x2 / 2)
        R = xp.sqrt(x2**2 / 4 + ((x1 + x3) / 2) ** 2)
        J = 2 * math.sqrt(2) * x1 * x2 * (x2**2 / 12 + ((x1 + x3) / 2) ** 2)
        tau_1 = P / (math.sqrt(2) * x1 * x2)
        tau_2 = M * R / J
        tau = xp.sqrt(tau_1**2 + tau_1 * tau_2 * x2 / R + tau_2**2)
        sigma = 6 * P * L / (x4 * x3**2)
        P_c = 4.013 * E * x3 * x4**3 / (6 * L**2)
        P_c = P_c * (1 - x3 / (2 * L) * math.sqrt(E / (4 * G)))

        return f1, f2, _violation([13600 - tau, 30000 - sigma, x4 - x1, P_c - P], xp)


class RE33(_RE):
    """RE33: disc brake design (mass, stopping time and constraint violation)."""

    _n_objectives = 3
    _bounds = [55.0, 75.0, 1000.0, 11.0], [80.0, 110.0, 3000.0, 20.0]

    def _objectives(self, x, xp):
        x1, x2, x3, x4 = x
        squares, cubes = x2**2 - x1**2, x2**3 - x1**3

        # Discs with equal radii have no friction surface
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = 4.9e-5 * squares * (x4 - 1)
            f2 = 9.82e6 * squares / (x3 * x4 * cubes)
            g = [
                x2 - x1 - 20,
                0.4 - x3 / (3.14 * squares),
                1 - 2.22e-3 * x3 * cubes / squares**2,
                2.66e-2 * x3 * x4 * cubes / squares - 900,
            ]

            return f1, f2, _violation(g, xp)


class RE34(_RE):
    """RE34: vehicle crashworthiness design (mass, acceleration and intrusion)."""

    _n_objectives = 3
    _bounds = [1.0] * 5, [3.0] * 5

    def _objectives(self, x, xp):
        x1, x2, x3, x4, x5 = x

        f1 = 1640.2823 + 2.3573285 * x1 + 2.3220035 * x2 + 4.5688768 * x3
        f1 = f1 + 7.7213633 * x4 + 4.4559504 * x5
        f2 = 6.5856 + 1.15 * x1 - 1.0427 * x2 + 0.9738 * x3 + 0.8364 * x4
        f2 = f2 - 0.3695 * x1 * x4 + 0.0861 * x1 * x5 + 0.3628 * x2 * x4
        f2 = f2 - 0.1106 * x1**2 - 0.3437 * x3**2 + 0.1764 * x4**2
        f3 = -0.0551 + 0.0181 * x1 + 0.1024 * x2 + 0.0421 * x3 - 0.0073 * x1 * x2
        f3 = f3 + 0.024 * x2 * x3 - 0.0118 * x2 * x4 - 0.0204 * x3 * x4
        f3 = f3 - 0.008 * x3 * x5 - 0.0241 * x2**2 + 0.0109 * x4**2

        return f1, f2, f3


class RE35(_RE):
    """RE35: speed reducer design (weight, stress and constraint violation)."""

    _n_objectives = 3
    _bounds = [2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0], [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5]

    def _objectives(self, x, xp):
        x1, x2, x3, x4, x5, x6, x7 = x
        x3 = xp.round(x3)

        f1 = 0.7854 * x1 * x2**2 * (10 * x3**2 / 3 + 14.933 * x3 - 43.0934)
        f1 = f1 - 1.508 * x1 * (x6**2 + x7**2) + 7.477 * (x6**3 + x7**3)
        f1 = f1 + 0.7854 * (x4 * x6**2 + x5 * x7**2)
        f2 = xp.sqrt((745 * x4 / (x2 * x3)) ** 2 + 1.69e7) / (0.1 * x6**3)
        stress = xp.sqrt((745 * x5 / (x2 * x3)) ** 2 + 1.575e8) / (0.1 * x7**3)
        g = [
            1 / 27 - 1 / (x1 * x2**2 * x3),
            1 / 397.5 - 1 / (x1 * x2**2 * x3**2),
            1 / 1.93 - x4**3 / (x2 * x3 * x6**4),
            1 / 1.93 - x5**3 / (x2 * x3 * x7**4),
            40 - x2 * x3,
            12 - x1 / x2,
            x1 / x2 - 5,
            x4 - 1.5 * x6 - 1.9,
            x5 - 1.1 * x7 - 1.9,
            1300 - f2,
            1100 - stress,
        ]

        return f1, f2, _violation(g, xp)


class RE36(_RE):
    """RE36: gear train design (ratio error, gear size and constraint violation)."""

    _n_objectives = 3
    _bounds = [12.0] * 4, [60.0] * 4

    def _objectives(self, x, xp):
        x = xp.round(x)
        f1 = xp.abs(6.931 - x[2] / x[0] * (x[3] / x[1]))

        return f1, xp.max(x, axis=0), _violation([0.5 - f1 / 6.931], xp)


class RE37(_RE):
    """RE37: rocket injector design (two temperatures and the combustion length)."""

    _n_objectives = 3
    _bounds = [0.0] * 4, [1.0] * 4

    def _objectives(self, x, xp):
        a, h, o, p = x

        f1 = 0.692 + 0.477 * a - 0.687 * h - 0.080 * o - 0.0650 * p - 0.167 * a**2
        f1 = f1 - 0.0129 * h * a + 0.0796 * h**2 - 0.0634 * o * a - 0.0257 * o * h
        f1 = f1 + 0.0877 * o**2 - 0.0521 * p * a + 0.00156 * p * h + 0.00198 * p * o
        f1 = f1 + 0.0184 * p**2

        f2 = 0.153 - 0.322 * a + 0.396 * h + 0.424 * o + 0.0226 * p + 0.175 * a**2
        f2 = f2 + 0.0185 * h * a - 0.0701 * h**2 - 0.251 * o * a + 0.179 * o * h
        f2 = f2 + 0.0150 * o**2 + 0.0134 * p * a + 0.0296 * p * h + 0.0752 * p * o
        f2 = f2 + 0.0192 * p**2

        f3 = 0.370 - 0.205 * a + 0.0307 * h + 0.108 * o + 1.019 * p - 0.135 * a**2
        f3 = f3 + 0.0141 * h * a + 0.0998 * h**2 + 0.208 * o * a - 0.0301 * o * h
        f3 = f3 - 0.226 * o**2 + 0.353 * p * a - 0.0497 * p * o - 0.423 * p**2
        f3 = f3 + 0.202 * h * a**2 - 0.281 * o * a**2 - 0.342 * h**2 * a
        f3 = f3 - 0.245 * h**2 * o + 0.281 * o**2 * h - 0.184 * p**2 * a
        f3 = f3 - 0.281 * h * a * o

        return f1, f2, f3


class RE41(_RE):
    """RE41: car side impact design (weight, force, velocity and violation)."""

    _n_objectives = 4
    _bounds = (
        [0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4],
        [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2],
    )

    def _objectives(self, x, xp):
        x1, x2, x3, x4, x5, x6, x7 = x

        f1 = 1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.78 * x5
        f1 = f1 + 0.00001 * x6 + 2.73 * x7
        f2 = 4.72 - 0.5 * x4 - 0.19 * x2 * x3
        v_mbp = 10.58 - 0.674 * x1 * x2 - 0.67275 * x2
        v_fd = 16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6

        load = 1.16 - 0.3717 * x2 * x4 - 0.0092928 * x3
        vc_1 = 0.261 - 0.0159 * x1 * x2 - 0.06486 * x1 - 0.019 * x2 * x7
        vc_1 = vc_1 + 0.0144 * x3 * x5 + 0.0154464 * x6
        vc_2 = 0.214 + 0.00817 * x5 - 0.045195 * x1 - 0.0135168 * x1
        vc_2 = vc_2 + 0.03099 * x2 * x6 - 0.018 * x2 * x7 + 0.007176 * x3
        vc_2 = vc_2 + 0.023232 * x3 - 0.00364 * x5 * x6 - 0.018 * x2**2
        vc_3 = 0.74 - 0.61 * x2 - 0.031296 * x3 - 0.031872 * x7 + 0.227 * x2**2
        rib_1 = 28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 1.27296 * x6 - 2.68065 * x7
        rib_2 = 33.86 + 2.95 * x3 - 5.057 * x1 * x2 - 3.795 * x2 - 3.4431 * x7 + 1.45728
        rib_3 = 46.36 - 9.9 * x2 - 4.4505 * x1
        g = [
            1 - load,
            0.32 - vc_1,
            0.32 - vc_2,
            0.32 - vc_3,
            32 - rib_1,
            32 - rib_2,
            32 - rib_3,
            4 - f2,
            9.9 - v_mbp,
            15.7 - v_fd,
        ]

        return f1, f2, 0.5 * (v_mbp + v_fd), _violation(g, xp)


class RE42(_RE):
    """RE42: conceptual marine design (cost, weight, negated cargo and violation)."""

    _n_objectives = 4
    _bounds = (
        [150.0, 20.0, 13.0, 10.0, 14.0, 0.63],
        [274.32, 32.31, 25.0, 11.71, 18.0, 0.75],
    )

    def _objectives(self, x, xp):
        L, B, D, T, V_k, C_B = x

        displacement = 1.025 * L * B * T * C_B
        froude = 0.5144 * V_k / xp.sqrt(9.8065 * L)
        a = 4977.06 * C_B**2 - 8105.61 * C_B + 4456.51
        b = -10847.2 * C_B**2 + 12817.0 * C_B - 6960.32
        power = displacement ** (2 / 3) * V_k**3 / (a + b * froude)

        outfit = L**0.8 * B**0.6 * D**0.3 * C_B**0.1
        steel = 0.034 * L**1.7 * B**0.7 * D**0.4 * C_B**0.5
        light_ship = steel + outfit + 0.17 * power**0.9
        dwt = displacement - light_ship

        ship_cost = 1.3 * (2000 * steel**0.85 + 3500 * outfit + 2400 * power**0.8)
        sea_days = 5000 / 24 * V_k
        consumption = 0.19 * power * 24 / 1000 + 0.2
        fuel_cost = 1.05 * consumption * sea_days * 100
        port_cost = 6.3 * dwt**0.8
        cargo = dwt - consumption * (sea_days + 5) - 2 * dwt**0.5
        trips = 350 / (sea_days + 2 * (cargo / 8000 + 0.5))

        annual_costs = 0.2 * ship_cost + 40000 * dwt**0.3
        annual_costs = annual_costs + (fuel_cost + port_cost) * trips
        annual_cargo = cargo * trips

        stability = 0.53 * T + (0.085 * C_B - 0.002) * B**2 / (T * C_B) - 1 - 0.52 * D
        g = [
            L / B - 6,
            15 - L / D,
            19 - L / T,
            0.45 * dwt**0.31 - T,
            0.7 * D + 0.7 - T,
            500000 - dwt,
            dwt - 3000,
            0.32 - froude,
            stability - 0.07 * B,
        ]

        return annual_costs / annual_cargo, light_ship, -annual_cargo, _violation(g, xp)


class RE61(_RE):
    """RE61: water resource planning (five costs and constraint violation)."""

    _n_objectives = 6
    _bounds = [0.01, 0.01, 0.01], [0.45, 0.10, 0.10]

    def _objectives(self, x, xp):
        x1, x2, x3 = x
        p = x1 * x2

        g = [
            1 - (0.00139 / p + 4.94 * x3 - 0.08),
            1 - (0.000306 / p + 1.082 * x3 - 0.0986),
            50000 - (12.307 / p + 49408.24 * x3 + 4051.02),
            16000 - (2.098 / p + 8046.33 * x3 - 696.71),
            10000 - (2.138 / p + 7883.39 * x3 - 705.04),
            2000 - (0.417 * p + 1721.26 * x3 - 136.54),
            550 - (0.164 / p + 631.13 * x3 - 54.48),
        ]

        return (
            106780.37 * (x2 + x3) + 61704.67,
            3000 * x1,
            305700 * 2289 * x2 / (0.06 * 2289) ** 0.65,
            250 * 2289 * xp.exp(-39.75 * x2 + 9.9 * x3 + 2.74),
            25 * (1.39 / p + 4940 * x3 - 80),
            _violation(g, xp),
        )


class RE91(_RE):
    """RE91: car cab design (weight and eight normalized impact measurements).

    The materials and the impact positions are random, so the objectives are noisy.
    """

    _n_objectives = 9
    _bounds = RE41._bounds

    def __init__(self, noisy: bool = True, env: Optional[Environment] = None) -> None:
        """Initialization method.

        Args:
            noisy: Whether the random variables are sampled at every evaluation, as in
                the original problem, or replaced by their means.
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        super().__init__(env)

        self.noisy = noisy

    def _objectives(self, x, xp):
        x1, x2, x3, x4, x5, x6, x7 = x

        noise = xp.zeros((4, x.shape[1]), dtype=x.dtype)
        if self.noisy:
            noise = xp.random.standard_normal(noise.shape).astype(x.dtype)
        x8, x9 = 0.006 * noise[0] + 0.345, 0.006 * noise[1] + 0.192
        x10, x11 = 10 * noise[2], 10 * noise[3]

        f1 = 1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.75 * x5
        f1 = f1 + 0.00001 * x6 + 2.73 * x7
        f2 = 1.16 - 0.3717 * x2 * x4 - 0.00931 * x2 * x10 - 0.484 * x3 * x9
        f2 = f2 + 0.01343 * x6 * x10
        f3 = 0.261 - 0.0159 * x1 * x2 - 0.188 * x1 * x8 - 0.019 * x2 * x7
        f3 = f3 + 0.0144 * x3 * x5 + 0.87570001 * x5 * x10 + 0.08045 * x6 * x9
        f3 = f3 + 0.00139 * x8 * x11 + 0.00001575 * x10 * x11
        f4 = 0.214 + 0.00817 * x5 - 0.131 * x1 * x8 - 0.0704 * x1 * x9
        f4 = f4 + 0.03099 * x2 * x6 - 0.018 * x2 * x7 + 0.0208 * x3 * x8
        f4 = f4 + 0.121 * x3 * x9 - 0.00364 * x5 * x6 + 0.0007715 * x5 * x10
        f4 = f4 - 0.0005354 * x6 * x10 + 0.00121 * x8 * x11 + 0.00184 * x9 * x10
        f4 = f4 - 0.018 * x2**2
        f5 = 0.74 - 0.61 * x2 - 0.163 * x3 * x8 + 0.001232 * x3 * x10
        f5 = f5 - 0.166 * x7 * x9 + 0.227 * x2**2
        rib_1 = 28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 0.0207 * x5 * x10 + 6.63 * x6 * x9
        rib_1 = rib_1 - 7.77 * x7 * x8 + 0.32 * x9 * x10
        rib_2 = 33.86 + 2.95 * x3 + 0.1792 * x10 - 5.057 * x1 * x2 - 11 * x2 * x8
        rib_2 = rib_2 - 0.0215 * x5 * x10 - 9.98 * x7 * x8 + 22 * x8 * x9
        rib_3 = 46.36 - 9.9 * x2 - 12.9 * x1 * x8 + 0.1107 * x3 * x10
        f7 = 4.72 - 0.5 * x4 - 0.19 * x2 * x3 - 0.0122 * x4 * x10
        f7 = f7 + 0.009325 * x6 * x10 + 0.000191 * x11**2
        f8 = 10.58 - 0.674 * x1 * x2 - 1.95 * x2 * x8 + 0.02054 * x3 * x10
        f8 = f8 - 0.0198 * x4 * x10 + 0.028 * x6 * x10
        f9 = 16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6 + 0.0432 * x9 * x10
        f9 = f9 - 0.0556 * x9 * x11 - 0.000786 * x11**2

        ratios = [
            f2,
            f3 / 0.32,
            f4 / 0.32,
            f5 / 0.32,
            (rib_1 + rib_2 + rib_3) / 3 / 32,
            f7 / 4,
            f8 / 9.9,
            f9 / 15.7,
        ]

        return (f1, *(xp.maximum(f, 0.0) for f in ratios))
