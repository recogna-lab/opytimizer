import numpy as np
import pytest

from opytimizer import benchmarks
from opytimizer.core import Environment

INDICES = [21, 22, 23, 24, 25, 31, 32, 33, 34, 35, 36, 37, 41, 42, 61, 91]
CLASSES = {i: getattr(benchmarks, f"RE{i}") for i in INDICES}

# Values at `_point`, computed by the authors' code (RE91 without noise)
REFERENCE = {
    21: [2044.25433486, 0.021382300594], 22: [314.76, 62.15526],
    23: [106652.151544, 0.0], 24: [3922.725, 0.0], 25: [15.7142321355, 5.05340736628],
    31: [286.893212502, 1.1463622214, 286.793212502],
    32: [33.178327186, 0.00390911826861, 0.0], 33: [3.239795475, 2.37084826227, 0.0],
    34: [1684.57283554, 9.9076055, 0.1116],
    35: [3927.84749275, 962.432154402, 1.01351351351],
    36: [5.27379918864, 43.0, 0.260900185924], 37: [0.46222915, 0.523771, 0.8151325],
    41: [27.9710588, 4.073795, 12.11525325, 2.64765126],
    42: [-467.526898241, 8461.83981542, 11071.1223339, 1.93884162757],
    61: [74892.045695, 492.0, 1569407.93072, 1961521.95555, 10312.2998891, 0.0],
    91: [27.9159338, 0.7706414, 0.68591525625, 0.621797928125, 0.97527878125,
         0.951290784375, 1.01844875, 0.966770050505, 0.933725031847],
}  # fmt: skip


def _gpu_env():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device available")
    return Environment("cupy", "float64")


def _create(i, **kwargs):
    return CLASSES[i](**({"noisy": False} if i == 91 else {}), **kwargs)


def _point(p):
    lb, ub = np.array(p.lower_bound), np.array(p.upper_bound)

    return lb + np.linspace(0.35, 0.65, p.n_variables) * (ub - lb)


def _sample(p, n, seed=0):
    rng = np.random.default_rng(seed)

    return rng.uniform(p.lower_bound, p.upper_bound, (n, p.n_variables))


@pytest.mark.parametrize("i", INDICES)
def test_re_reference_values(i):
    p = _create(i)

    assert p.n_objectives == i // 10
    assert np.allclose(p(_point(p)), REFERENCE[i], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("i", INDICES)
def test_re_batch_matches_single(i):
    p = _create(i)
    X = _sample(p, 8)
    F = p(X)

    assert F.shape == (8, p.n_objectives)
    assert np.allclose(F, [p(x) for x in X])
    assert np.allclose(F, p(X[:, :, None]))


@pytest.mark.parametrize("i", INDICES)
def test_re_pareto_front(i):
    p = _create(i)
    front, small = p.pareto_front(), p.pareto_front(n_points=20)

    assert front.shape[1] == p.n_objectives and len(front) <= 1000
    assert small.shape == (20, p.n_objectives) and np.all(np.isfinite(front))

    # No solution dominates the points of the front
    F = p(_sample(p, 500))
    no_worse = np.all(F[:, None] <= small[None], axis=2)
    better = np.any(F[:, None] < small[None] * (1 - 1e-6) - 1e-9, axis=2)
    if i not in (42, 91):
        assert not np.any(no_worse & better)


def test_re_discrete_variables():
    # Values are replaced by the closest ones allowed
    for name, x, y in (
        ("RE22", [0.43, 5, 5], [0.44, 5, 5]),
        ("RE25", [5.2, 1, 0.2], [5, 1, 0.207]),
        ("RE36", [12.4, 15.6, 20, 30], [12, 16, 20, 30]),
    ):
        p = getattr(benchmarks, name)()
        assert np.allclose(p(x), p(y))


def test_re91_noise():
    x = _point(benchmarks.RE91())
    np.random.seed(0)
    a, b = benchmarks.RE91()(x), benchmarks.RE91()(x)
    mean = benchmarks.RE91()(np.tile(x, (20000, 1))).mean(axis=0)

    # The weight is not random
    assert a[0] == b[0] and not np.allclose(a[1:], b[1:])
    assert np.allclose(mean[[1, 5]], np.array(REFERENCE[91])[[1, 5]], atol=5e-3)


@pytest.mark.parametrize("i", INDICES)
def test_re_gpu(i):
    env = _gpu_env()
    import cupy as cp

    p = _create(i)
    X = _sample(p, 8)
    gpu = _create(i, env=env)
    F = gpu(cp.asarray(X))

    assert isinstance(F, cp.ndarray) and isinstance(gpu.pareto_front(10), cp.ndarray)
    assert np.allclose(F.get(), p(X), rtol=1e-9, atol=1e-7)
