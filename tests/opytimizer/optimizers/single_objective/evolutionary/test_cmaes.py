import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.optimizers.single_objective.evolutionary import cmaes
from opytimizer.spaces import HyperComplexSpace, search


def _require_cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")

    return cp


def _space(
    n_agents=12, n_variables=5, n_dimensions=1, dtype="float64", seed=0, backend="cupy"
):
    env = Environment(backend, dtype)
    np.random.seed(seed)
    env.xp.random.seed(seed)

    if n_dimensions > 1:
        return HyperComplexSpace(
            n_agents, n_variables, n_dimensions, 1, env=env, tensorized=True
        )

    bounds = [-5] * n_variables, [5] * n_variables
    return search.SearchSpace(
        n_agents, n_variables, 1, *bounds, env=env, tensorized=True
    )


def _sphere(x):
    return (x**2).sum(axis=(1, 2))


def _step(optimizer, space):
    optimizer.update(space)
    space.clip_by_bound()
    optimizer.evaluate(space, Function(_sphere))


def _start(space, **params):
    optimizer = cmaes.CMAESCuda(params)
    optimizer.compile(space)
    optimizer.evaluate(space, Function(_sphere))

    return optimizer


def _reference(opt, X, F, state):
    """One iteration of the adaptation, written with NumPy."""
    mean, sigma, factor, C, p_sigma, p_c = state
    weights = opt.weights.get().astype(np.float64)

    y = (X[np.argsort(F)[: opt.mu]] - mean) / sigma
    step = weights @ y

    cs, cc = opt.c_sigma, opt.c_c
    p_sigma = (1 - cs) * p_sigma + np.sqrt(cs * (2 - cs) * opt.mu_eff) * (
        np.linalg.solve(factor, step)
    )
    norm = np.linalg.norm(p_sigma)
    limit = (1.4 + 2 / (opt.dim + 1)) * opt.chi_n
    limit *= np.sqrt(1 - (1 - cs) ** (2 * (opt.iteration + 1)))
    h = float(norm < limit)
    p_c = (1 - cc) * p_c + h * np.sqrt(cc * (2 - cc) * opt.mu_eff) * step

    decay = 1 - opt.c_1 - opt.c_mu + opt.c_1 * (1 - h) * cc * (2 - cc)
    C = decay * C + opt.c_1 * np.outer(p_c, p_c) + opt.c_mu * (y.T * weights) @ y
    new_sigma = sigma * np.exp(min(cs / opt.d_sigma * (norm / opt.chi_n - 1), 1))

    # The decomposition is lazy when the covariance changes slowly
    if (opt.iteration + 1) % opt.decomp_per_iter == 0:
        factor = np.linalg.cholesky(C)

    return mean + sigma * step, new_sigma, factor, C, p_sigma, p_c


def _state(opt):
    values = (opt.mean, opt.sigma, opt._factor, opt.C, opt.p_sigma, opt.p_c)
    return tuple(v.get().astype(np.float64) for v in values)


# Two agents select a single one, whose rank-mu update has no weight
@pytest.mark.parametrize("n_agents, n_dimensions", [(12, 1), (7, 2), (2, 1), (600, 1)])
@pytest.mark.parametrize("dtype, tol", [("float32", 1e-4), ("float64", 1e-10)])
def test_cmaes_cuda_adaptation(dtype, tol, n_agents, n_dimensions):
    _require_cuda()
    space = _space(n_agents, 5, n_dimensions, dtype)
    optimizer = _start(space, sigma=2.0)

    for _ in range(5):
        X = space.X.get().reshape(n_agents, -1).astype(np.float64)
        expected = _reference(optimizer, X, space.F.get(), _state(optimizer))
        _step(optimizer, space)

        for value, reference in zip(_state(optimizer), expected):
            np.testing.assert_allclose(value, reference, rtol=tol, atol=tol)

    for value in (space.X, optimizer.C, optimizer._factor, optimizer.sigma):
        assert value.dtype == dtype


def test_cmaes_cuda_larger_than_a_block():
    _require_cuda()
    space = _space(20, 300)
    optimizer = _start(space)
    assert optimizer.decomp_per_iter > 1
    optimizer.decomp_per_iter = 1

    X = space.X.get()[:, :, 0]
    expected = _reference(optimizer, X, space.F.get(), _state(optimizer))
    _step(optimizer, space)

    for value, reference in zip(_state(optimizer), expected):
        np.testing.assert_allclose(value, reference, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cmaes_cuda_sampling(dtype):
    cp = _require_cuda()
    space = _space(200001, 3, dtype=dtype)
    optimizer = _start(space, sigma=0.5)

    optimizer._factor = cp.asarray([[2, 0, 0], [1, 1, 0], [-1, 0.5, 3]], dtype=dtype)
    optimizer.mean = cp.asarray([1, -2, 3], dtype=dtype)
    optimizer._sample(space)

    X = space.X.get()[:, :, 0].astype(np.float64)
    factor = optimizer._factor.get().astype(np.float64)
    np.testing.assert_allclose(X.mean(axis=0), [1, -2, 3], atol=0.02)
    np.testing.assert_allclose(np.cov(X.T), 0.25 * factor @ factor.T, atol=0.04)

    # Kurtosis and tails of a normal distribution
    Z = np.linalg.solve(factor, ((X - [1, -2, 3]) / 0.5).T)
    np.testing.assert_allclose((Z**4).mean(axis=1), 3, atol=0.1)
    assert 4 < np.abs(Z).max() < 7


@pytest.mark.parametrize("n_variables", [5, 300])
def test_cmaes_cuda_recovers_from_an_invalid_covariance(n_variables):
    cp = _require_cuda()
    space = _space(12, n_variables, dtype="float32")
    optimizer = _start(space)
    _step(optimizer, space)

    # A slightly negative eigenvalue, as the ones that come from rounding errors
    q = np.linalg.qr(np.random.randn(n_variables, n_variables))[0]
    values = np.linspace(0.5, 1, n_variables)
    values[0] = -1e-7
    optimizer.C = cp.asarray((q * values) @ q.T, dtype="float32")
    previous, C = optimizer._factor.copy(), optimizer.C.copy()

    optimizer._decompose()
    assert (optimizer._factor == previous).all()
    assert (cp.diag(optimizer.C) > cp.diag(C)).all()

    optimizer._decompose()
    factor = optimizer._factor
    assert not (factor == previous).all()
    np.testing.assert_allclose((factor @ factor.T).get(), optimizer.C.get(), atol=1e-5)

    _step(optimizer, space)
    assert cp.isfinite(space.X).all()


def test_cmaes_cuda_compile_restores_the_state():
    cp = _require_cuda()
    space = _space()
    X = space.X.copy()

    optimizer = cmaes.CMAESCuda({"sigma": 0.3})
    optimizer.compile(space)

    assert (space.X == X).all()
    assert float(optimizer.sigma) == 0.3
    assert optimizer.iteration == 0
    assert cp.isinf(optimizer.global_best_fit)
    assert (optimizer.C == cp.eye(5)).all() and (optimizer._factor == cp.eye(5)).all()
    np.testing.assert_allclose(optimizer.mean.get(), X.mean(axis=0).ravel().get())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cmaes_cuda_converges_and_is_reproducible(dtype):
    _require_cuda()
    runs = []
    for _ in range(2):
        space = _space(20, 10, dtype=dtype, seed=3)
        optimizer = _start(space, sigma=2.0)
        for _ in range(150):
            _step(optimizer, space)
        runs.append(space.X.get())
        assert float(optimizer.global_best_fit) < 1e-6
        np.testing.assert_allclose(
            float(_sphere(optimizer.global_best_position[None])[0]),
            float(optimizer.global_best_fit),
            rtol=1e-5,
        )

    np.testing.assert_array_equal(*runs)


def test_cmaes_cuda_validates_its_inputs():
    _require_cuda()
    with pytest.raises(e.ValueError):
        cmaes.CMAESCuda().compile(
            search.SearchSpace(
                4, 1, 1, [0], [1], env=Environment("numpy", "float64"), tensorized=True
            )
        )

    space = _space()
    optimizer = cmaes.CMAESCuda()
    optimizer.compile(space)
    with pytest.raises(e.SizeError):
        optimizer.evaluate(space, Function(lambda x: (x**2).sum(axis=1)))


def test_cmaes_cuda_saves_and_loads(tmp_path):
    _require_cuda()
    runner = Opytimizer(
        _space(),
        cmaes.CMAESCuda(),
        Function(_sphere),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(3))
    runner.save(str(tmp_path / "cmaes.pkl"))

    loaded = Opytimizer.load(str(tmp_path / "cmaes.pkl"))
    loaded.start(MaxIterations(10))
    assert np.isfinite(float(loaded.space.best_agent.fit))


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cmaes_tensor_keeps_the_precision(backend, dtype):
    if backend == "cupy":
        _require_cuda()
    space = _space(dtype=dtype, backend=backend)
    optimizer = cmaes.CMAESTensor()
    optimizer.compile(space)
    optimizer.evaluate(space, Function(_sphere))

    for _ in range(3):
        _step(optimizer, space)

    for name in ("weights", "_cmu_weights", "mean", "p_sigma", "p_c", "sigma", "C"):
        assert getattr(optimizer, name).dtype == dtype, name
    for value in (space.X, space.F, optimizer._transform, optimizer.C_invsqrt):
        assert value.dtype == dtype
