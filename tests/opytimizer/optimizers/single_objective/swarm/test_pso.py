import numpy as np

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
    import pytest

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
