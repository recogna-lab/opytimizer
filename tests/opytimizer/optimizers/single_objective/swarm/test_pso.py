import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer.core import Function
from opytimizer.optimizers.single_objective.swarm import pso
from opytimizer.spaces import search


def test_pso_params():
    params = {"w": 2, "c1": 1.7, "c2": 1.7}

    new_pso = pso.PSO(params=params)

    assert new_pso.w == 2

    assert new_pso.c1 == 1.7

    assert new_pso.c2 == 1.7


def test_pso_params_setter():
    new_pso = pso.PSO()

    try:
        new_pso.w = "a"
    except:
        new_pso.w = 1

    try:
        new_pso.w = -1
    except:
        new_pso.w = 1

    assert new_pso.w == 1

    try:
        new_pso.c1 = "b"
    except:
        new_pso.c1 = 1.5

    try:
        new_pso.c1 = -1
    except:
        new_pso.c1 = 1.5

    assert new_pso.c1 == 1.5

    try:
        new_pso.c2 = "c"
    except:
        new_pso.c2 = 1.5

    try:
        new_pso.c2 = -1
    except:
        new_pso.c2 = 1.5

    assert new_pso.c2 == 1.5


def test_pso_compile():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_pso = pso.PSO()
    new_pso.compile(search_space)

    try:
        new_pso.local_position = 1
    except:
        new_pso.local_position = np.array([1])

    assert new_pso.local_position == np.array([1])

    try:
        new_pso.velocity = 1
    except:
        new_pso.velocity = np.array([1])

    assert new_pso.velocity == np.array([1])


def test_pso_evaluate():
    def square(x):
        return np.sum(x**2)

    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_pso = pso.PSO()
    new_pso.compile(search_space)

    new_pso.evaluate(search_space, square)


def test_pso_update():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_pso = pso.PSO()
    new_pso.compile(search_space)

    new_pso.update(search_space)


def test_aiwpso_compute_success():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_aiwpso = pso.AIWPSO()
    new_aiwpso.compile(search_space)

    new_aiwpso.fitness = [1, 1]
    new_aiwpso._compute_success(search_space.agents)


def test_aiwpso_update():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_aiwpso = pso.AIWPSO()
    new_aiwpso.compile(search_space)

    new_aiwpso.update(search_space, 0)


def test_rpso_compile():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_rpso = pso.RPSO()
    new_rpso.compile(search_space)

    try:
        new_rpso.local_position = 1
    except:
        new_rpso.local_position = np.array([1])

    assert new_rpso.local_position == np.array([1])

    try:
        new_rpso.velocity = 1
    except:
        new_rpso.velocity = np.array([1])

    assert new_rpso.velocity == np.array([1])

    try:
        new_rpso.mass = 1
    except:
        new_rpso.mass = np.array([1])

    assert new_rpso.mass == np.array([1])


def test_rpso_update():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_rpso = pso.RPSO()
    new_rpso.compile(search_space)

    new_rpso.update(search_space)


def test_savpso_update():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_savpso = pso.SAVPSO()
    new_savpso.compile(search_space)

    new_savpso.update(search_space)


def test_vpso_compile():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_vpso = pso.VPSO()
    new_vpso.compile(search_space)

    try:
        new_vpso.local_position = 1
    except:
        new_vpso.local_position = np.array([1])

    assert new_vpso.local_position == np.array([1])

    try:
        new_vpso.velocity = 1
    except:
        new_vpso.velocity = np.array([1])

    assert new_vpso.velocity == np.array([1])

    try:
        new_vpso.v_velocity = 1
    except:
        new_vpso.v_velocity = np.array([1])

    assert new_vpso.v_velocity == np.array([1])


def test_vpso_update():
    search_space = search.SearchSpace(
        n_agents=2,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_vpso = pso.VPSO()
    new_vpso.compile(search_space)

    new_vpso.update(search_space)


def _tensor_space(xp_name, dtype, n_agents=8, n_variables=6):
    from opytimizer.core import Environment

    env = Environment(xp_name, dtype)
    space = search.SearchSpace(
        n_agents=n_agents,
        n_variables=n_variables,
        n_objectives=1,
        lower_bound=[-10.0] * n_variables,
        upper_bound=[10.0] * n_variables,
        env=env,
        tensorized=True,
    )
    return env, space


def _cognitive_coefficients(optimizer, env, space):
    """Velocity after one update with w = c2 = 0 and lbest - x = 1, i.e. c1 * r1."""
    xp = env.xp
    optimizer.compile(space)
    optimizer.w, optimizer.c1, optimizer.c2 = 0.0, 1.0, 0.0
    optimizer.local_position = space.X + 1.0
    optimizer.global_best_position = xp.zeros_like(optimizer.global_best_position)
    optimizer.update(space)
    v = optimizer.velocity
    return np.asarray(v.get() if hasattr(v, "get") else v).reshape(space.n_agents, -1)


def _assert_per_dimension(r1):
    assert np.all((r1 >= 0.0) & (r1 <= 1.0))
    # one coefficient per agent and variable: values differ across the variables of an agent
    assert np.all(r1.std(axis=1) > 0.0)


def test_pso_tensor_numpy_per_dimension_coefficients():
    np.random.seed(0)
    env, space = _tensor_space("numpy", "float32")

    _assert_per_dimension(_cognitive_coefficients(pso.PSOTensor(), env, space))


def _require_cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")
    return cp


def test_pso_tensor_cuda_per_dimension_coefficients():
    cp = _require_cuda()
    cp.random.seed(0)
    env, space = _tensor_space("cupy", "float32")

    _assert_per_dimension(_cognitive_coefficients(pso.PSOTensor(), env, space))


def test_pso_cuda_per_dimension_coefficients():
    cp = _require_cuda()
    for dtype in ("float32", "float64"):
        cp.random.seed(0)
        env, space = _tensor_space("cupy", dtype)

        _assert_per_dimension(_cognitive_coefficients(pso.PSOCuda(), env, space))


def _sphere(x):
    return (x**2).sum(axis=(1, 2))


def test_pso_cuda_update_rule():
    cp = _require_cuda()
    for dtype, n_agents, n_variables in (("float32", 7, 5), ("float64", 40, 300)):
        cp.random.seed(0)
        _, space = _tensor_space("cupy", dtype, n_agents, n_variables)
        optimizer = pso.PSOCuda()
        optimizer.compile(space)
        assert (optimizer.velocity == 0).all()

        X = space.X.copy()
        optimizer.velocity = velocity = cp.random.uniform(-1, 1, X.shape).astype(dtype)
        optimizer.local_position = X + 1
        optimizer.global_best_position = X[0] + 2
        previous = velocity.copy()

        # A coefficient at a time, with the same random numbers
        optimizer._key = cp.asarray([1, 2], dtype=np.uint32)
        moves = {}
        for name, factors in (
            ("inertia", (0.5, 0.0, 0.0)),
            ("cognitive", (0.0, 1.0, 0.0)),
            ("social", (0.0, 0.0, 1.0)),
            ("all", (0.5, 2.0, 3.0)),
        ):
            space.X, optimizer.velocity = X.copy(), previous.copy()
            optimizer.w, optimizer.c1, optimizer.c2 = factors
            optimizer._iteration = 0
            optimizer.update(space)
            moves[name] = optimizer.velocity
            cp.testing.assert_array_equal(space.X, X + optimizer.velocity)

        tol = 1e-4 if dtype == "float32" else 1e-12
        r1, r2 = moves["cognitive"], moves["social"] / (X[0] + 2 - X)
        expected = moves["inertia"] + 2 * moves["cognitive"] + 3 * moves["social"]
        cp.testing.assert_allclose(moves["inertia"], 0.5 * previous, atol=tol)
        cp.testing.assert_allclose(moves["all"], expected, atol=tol)

        for r in (r1, r2):
            assert (r >= 0).all() and (r < 1.001).all()
            assert cp.unique(r.round(7)).size > 0.9 * r.size
        if r1.size > 1000:
            assert abs(float(r1.mean()) - 0.5) < 0.02
            assert abs(float(cp.corrcoef(r1.ravel(), r2.ravel())[0, 1])) < 0.05


def test_pso_cuda_bests():
    cp = _require_cuda()
    cp.random.seed(0)
    _, space = _tensor_space("cupy", "float64", 30, 4)
    optimizer = pso.PSOCuda()
    optimizer.compile(space)

    # The reference keeps the history of every agent
    positions, fits = [], []
    for i in range(15):
        fit = _sphere(space.X)
        if i == 3:
            fit[2] = cp.nan
        optimizer.evaluate(space, Function(lambda x, fit=fit: fit))
        positions.append(space.X.get())
        fits.append(np.where(np.isnan(fit.get()), np.inf, fit.get()))

        best = np.argmin(fits, axis=0)
        expected = np.asarray(positions)[best, np.arange(30)]
        np.testing.assert_array_equal(optimizer.local_position.get(), expected)
        np.testing.assert_array_equal(optimizer.local_fit.get(), np.min(fits, axis=0))

        winner = np.argmin(np.min(fits, axis=0))
        assert float(optimizer.global_best_fit) == np.min(fits)
        np.testing.assert_array_equal(
            optimizer.global_best_position.get(), expected[winner]
        )

        optimizer.update(space)
        space.clip_by_bound()


def test_pso_cuda_converges_and_is_reproducible():
    cp = _require_cuda()
    runs = []
    for _ in range(2):
        cp.random.seed(1)
        np.random.seed(1)
        _, space = _tensor_space("cupy", "float32", 50, 5)
        optimizer = pso.PSOCuda()
        optimizer.compile(space)
        for _ in range(200):
            optimizer.evaluate(space, Function(_sphere))
            optimizer.update(space)
            space.clip_by_bound()
        assert float(optimizer.global_best_fit) < 1e-6
        runs.append(space.X.get())

    np.testing.assert_array_equal(*runs)


def test_pso_cuda_validates_its_inputs():
    _require_cuda()
    with pytest.raises(e.ValueError):
        pso.PSOCuda().compile(_tensor_space("numpy", "float64")[1])

    _, space = _tensor_space("cupy", "float64")
    optimizer = pso.PSOCuda()
    optimizer.compile(space)
    with pytest.raises(e.SizeError):
        optimizer.evaluate(space, Function(lambda x: (x**2).sum(axis=1)))
