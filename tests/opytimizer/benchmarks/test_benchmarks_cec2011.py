import numpy as np
import pytest

from opytimizer import benchmarks
from opytimizer.benchmarks import cec2011
from opytimizer.core import Environment, Function
from opytimizer.spaces import SearchSpace

CEC2011 = [getattr(benchmarks, f"CEC2011F{i}") for i in range(1, 21)]
SIZES = [6, 30, 1, 1, 30, 30, 20, 7, 126, 12, 120, 216, 6, 13, 15, 40, 140, 96, 96, 96]

# Values at `_point`, computed by a loop translation of the reference MATLAB code
REFERENCE = {
    1: 242.303534715, 2: 321640.216755, 3: 4.8752189189e-05, 4: 27.3945819844,
    5: 6719.32371654, 6: 4670.46760789, 7: 10.5, 8: 18670.6742482, 9: 4039258.86248,
    10: 2.99373959804, 11: 2509364.63665, 12: 8121359.40833, 13: 16407852.5173,
    14: 20529943.3806, 15: 33096235.0433, 16: 175954885.063, 17: 37391900918.9,
    18: 303199045.547, 19: 303737995.547, 20: 303199045.547,
}  # fmt: skip


def _gpu_env():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device available")
    return Environment("cupy", "float64")


def _point(p):
    lb, ub = np.array(p.lower_bound), np.array(p.upper_bound)

    return lb + np.linspace(0.35, 0.65, p.n_variables) * (ub - lb)


def _sample(p, n, seed=0):
    rng = np.random.default_rng(seed)

    return rng.uniform(p.lower_bound, p.upper_bound, (n, p.n_variables))


@pytest.mark.parametrize("i", range(1, 21))
def test_cec2011_reference_values(i):
    p = CEC2011[i - 1]()

    assert p.n_variables == SIZES[i - 1] and p.n_objectives == 1
    assert np.isclose(float(p(_point(p))), REFERENCE[i], rtol=1e-8)


@pytest.mark.parametrize("cls", CEC2011, ids=lambda c: c.__name__)
def test_cec2011_batch_matches_single(cls):
    p = cls()
    X = _sample(p, 6)
    F = p(X)

    assert F.shape == (6,) and np.all(np.isfinite(F))
    assert np.allclose(F, [float(p(x)) for x in X], rtol=1e-9)
    assert np.allclose(F, p(X[:, :, None]), rtol=1e-9)


@pytest.mark.parametrize("cls", CEC2011, ids=lambda c: c.__name__)
def test_cec2011_float32(cls):
    p = cls(env=Environment("numpy", "float32"))
    F = p(_sample(p, 6))

    assert F.dtype == np.float32 and np.all(np.isfinite(F))


@pytest.mark.parametrize(
    "i,x",
    [
        (1, [1.0, 5.0, -1.5, 4.8, 2.0, 4.9]),
        (3, [0.78915]),
        (4, [0.959709873845]),
        (8, [8.6, 9, 13.1, 8.8, 13.2, 10.6, 5.5]),
        (
            10,
            # fmt: off
            [0.9999998, 0.6254712, 0.4145265, 0.2000014, 0.4192975,
             0.3983745, -30.8373306, 17.0561086, -85.1060382,
             53.9830434, 89.8636912, -30.6813517],
            # fmt: on
        ),
    ],
)
def test_cec2011_best_known_values(i, x):
    p = CEC2011[i - 1]()

    assert np.isclose(float(p(x)), p.best_known_value, rtol=1e-3, atol=1e-9)


def test_cec2011_coincident_atoms():
    # Overlapping atoms must not produce undefined values
    for cls in (benchmarks.CEC2011F2, benchmarks.CEC2011F5, benchmarks.CEC2011F6):
        assert np.isfinite(float(cls()(np.zeros(30))))


def test_cec2011_zones():
    # F19 only differs from F18 by the prohibited zones, which F20 ignores
    X = _sample(benchmarks.CEC2011F18(), 10)
    f18, f19, f20 = (c()(X) for c in CEC2011[17:])

    assert np.all(f19 > f18) and np.array_equal(f18, f20)


def test_cec2011_ode45():
    # Exponential decay, with a tight tolerance
    y0 = np.ones((3, 1))
    rate = np.array([[1.0], [2.0], [5.0]])
    y, total = cec2011._ode45(lambda y: -rate * y, y0, 1.0, np, rtol=1e-6, atol=1e-9)

    assert np.allclose(y, np.exp(-rate), rtol=1e-5)
    assert np.all(total[:, 1] % 4 == 1)


def test_cec2011_with_function():
    p = benchmarks.CEC2011F13()
    space = SearchSpace(5, p.n_variables, 1, p.lower_bound, p.upper_bound)
    f = Function(p)

    assert np.isfinite(float(f(space.agents[0].position)))


@pytest.mark.parametrize("cls", CEC2011, ids=lambda c: c.__name__)
def test_cec2011_gpu(cls):
    env = _gpu_env()
    import cupy as cp

    p = cls()
    X = _sample(p, 4)
    F = cls(env=env)(cp.asarray(X))

    assert isinstance(F, cp.ndarray)
    assert np.allclose(F.get(), p(X), rtol=1e-7)
