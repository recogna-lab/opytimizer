import numpy as np
import pytest

from opytimizer import benchmarks
from opytimizer.benchmarks import cec2020_rw
from opytimizer.core import Environment
from opytimizer.utils import exception as e

INDICES = list(range(15, 34))
CLASSES = {i: getattr(benchmarks, f"CEC2020RC{i}") for i in INDICES}

# Number of variables, inequality and equality constraints
SIZES = {
    15: (7, 11, 0), 16: (14, 15, 0), 17: (3, 4, 0), 18: (4, 4, 0), 19: (4, 5, 0),
    20: (2, 3, 0), 21: (5, 8, 0), 22: (9, 10, 1), 23: (5, 8, 3), 24: (7, 7, 0),
    25: (4, 7, 0), 26: (22, 86, 0), 27: (10, 3, 0), 28: (10, 9, 0), 29: (4, 1, 0),
    30: (3, 8, 0), 31: (4, 0, 0), 32: (5, 6, 0), 33: (30, 30, 0),
}  # fmt: skip

# Objective and violation at `_point`, computed by a translation of the MATLAB code
REFERENCE = {
    15: (3917.5973432, 0.0921375921376), 16: (4446218.01945, 8.28289124342),
    17: (5.17709711719, 0.251191156678), 18: (99267.5863467, 0.0055875),
    19: (9.67939944055, 0.0), 20: (163.994949366, 0.571428571429),
    21: (1.92898999262, 0.0), 22: (1.19814814815, 321.694284135),
    23: (3.44679494096, 83.1639817095), 24: (45.8153284625, 7.71491586268),
    25: (916.035397274, 14252.1826292), 26: (3.54001078024, 46704.4333506),
    27: (768.37208076, 0.0422935407571), 28: (63656.3185335, 2.0149530224),
    29: (12686037.3225, 0.56984609352), 30: (2.62663334984, 173961.122253),
    31: (0.192768422433, 0.0), 32: (-27831.9485293, 0.111049502333),
    33: (14.0241262034, 0.0),
}  # fmt: skip


def _gpu_env():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device available")
    return Environment("cupy", "float64")


def _point(i, p):
    if i == 24:
        return np.array([149, 140, 190, 5, 140, 120, 2.2])
    lb, ub = np.array(p.lower_bound), np.array(p.upper_bound)

    return lb + np.linspace(0.35, 0.65, p.n_variables) * (ub - lb)


def _sample(p, n, seed=0):
    rng = np.random.default_rng(seed)

    return rng.uniform(p.lower_bound, p.upper_bound, (n, p.n_variables))


@pytest.mark.parametrize("i", INDICES)
def test_cec2020_rc_reference_values(i):
    p = CLASSES[i]()
    x = _point(i, p)
    g, h = p.constraints(x)
    f, violation = REFERENCE[i]

    assert (p.n_variables, len(g), len(h)) == SIZES[i]
    assert np.isclose(float(p.objective(x)), f, rtol=1e-8)
    assert np.isclose(float(p.violation(x)), violation, rtol=1e-8, atol=1e-12)

    total = violation * max(1, len(g) + len(h))
    assert np.isclose(float(p(x)), f + 1e10 * total, rtol=1e-8)


@pytest.mark.parametrize("i", INDICES)
def test_cec2020_rc_batch_matches_single(i):
    p = CLASSES[i]()
    X = _sample(p, 6)
    F = p(X)
    g, h = p.constraints(X)

    assert F.shape == (6,) and np.all(np.isfinite(F))
    assert g.shape == (6, SIZES[i][1]) and h.shape == (6, SIZES[i][2])
    assert np.allclose(F, [float(p(x)) for x in X], rtol=1e-9)
    assert np.allclose(F, p(X[:, :, None]), rtol=1e-9)
    assert np.allclose(CLASSES[i](penalty=0)(X), p.objective(X))


@pytest.mark.parametrize(
    "i,x",
    [
        (17, [0.05168906, 0.35671773, 11.28896595]),
        (18, [13, 7, 42.0984456, 176.6365958]),
        (20, [0.7886751, 0.4082483]),
        (22, [34, 25, 33, 32, 34, 116, 1, 4, 1]),
        (25, [5.955511371494, 5.3887159118086, 5.3586973e-06, 2.2566379786772]),
        (28, [131.2, 18, 5, 0.6, 0.6, 0.45, 0.65, 0.3, 0.06, 0.6]),
        (30, [9, 1.2230410, 36]),
        (32, [78, 33, 29.9952560, 45, 36.7758129]),
        (33, np.ones(30)),
    ],
)
def test_cec2020_rc_best_known_values(i, x):
    p = CLASSES[i]()

    assert np.isclose(float(p.objective(x)), p.best_known_value, rtol=1e-3)
    assert np.all(np.nan_to_num(p.constraints(x)[0]) <= 2e-2 * 1e5)


def test_cec2020_rc_undefined_constraints():
    # x = 0 divides by zero, and an impossible gripper has complex forces
    g, _ = benchmarks.CEC2020RC20().constraints([0.0, 0.0])
    assert np.all(np.isfinite(g)) and g[0] == 1e6

    p = benchmarks.CEC2020RC24()
    x = [10, 10, 100, 0, 10, 300, 1]
    assert float(p.objective(x)) == 1e4
    assert np.all(p.constraints(x)[0][:4] == 1e4)


def test_cec2020_rc_arguments():
    for name in ("penalty", "tolerance"):
        with pytest.raises(e.TypeError):
            benchmarks.CEC2020RC15(**{name: "a"})
        with pytest.raises(e.ValueError):
            benchmarks.CEC2020RC15(**{name: -1})

    # The equality of RC23 is satisfied within the tolerance
    x = _point(23, benchmarks.CEC2020RC23())
    strict = benchmarks.CEC2020RC23(tolerance=0).violation(x)
    assert strict > benchmarks.CEC2020RC23(tolerance=1e-2).violation(x)


def test_cec2020_rc_fminbnd():
    center = np.array([0.0, 1.0, 2.5, 7.0])
    x = cec2020_rw._fminbnd(
        lambda z: (z - center) ** 2, np.zeros(4), np.full(4, 5.0), np
    )

    assert np.allclose(x, [0.0, 1.0, 2.5, 5.0], atol=2e-4)


@pytest.mark.parametrize("i", INDICES)
def test_cec2020_rc_gpu(i):
    env = _gpu_env()
    import cupy as cp

    p = CLASSES[i]()
    X = _sample(p, 4)
    gpu = CLASSES[i](env=env)
    F = gpu(cp.asarray(X))

    assert isinstance(F, cp.ndarray)
    assert np.allclose(F.get(), p(X), rtol=1e-7)
    assert np.allclose(gpu.objective(X).get(), p.objective(X), rtol=1e-7)
