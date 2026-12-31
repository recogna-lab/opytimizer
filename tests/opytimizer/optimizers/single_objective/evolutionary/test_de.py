import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxEvaluations, MaxIterations
from opytimizer.optimizers.single_objective.evolutionary import de
from opytimizer.spaces import HyperComplexSpace, search
from opytimizer.utils.callback import Callback


def test_de_params():
    params = {"CR": 0.9, "F": 0.7}

    new_de = de.DE(params=params)

    assert new_de.CR == 0.9

    assert new_de.F == 0.7


def test_de_params_setter():
    new_de = de.DE()

    try:
        new_de.CR = "a"
    except:
        new_de.CR = 0.5

    try:
        new_de.CR = -1
    except:
        new_de.CR = 0.5

    assert new_de.CR == 0.5

    try:
        new_de.F = "b"
    except:
        new_de.F = 0.5

    try:
        new_de.F = -1
    except:
        new_de.F = 0.5

    assert new_de.F == 0.5


def test_de_mutate_agent():
    new_de = de.DE()

    search_space = search.SearchSpace(
        n_agents=4,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    agent = new_de._mutate_agent(
        search_space.agents[0],
        search_space.agents[1],
        search_space.agents[2],
        search_space.agents[3],
    )

    assert agent.position[0][0] != 0


def test_de_mutate_agent_keeps_the_original():
    np.random.seed(0)
    agents = search.SearchSpace(4, 5, 1, [-5] * 5, [5] * 5).agents
    positions = [agent.position.copy() for agent in agents]

    trial = de.DE()._mutate_agent(*agents)
    trial.position += 1.0
    trial.fit = -1.0

    for agent, position in zip(agents, positions):
        assert np.array_equal(agent.position, position)
        assert agent.fit != -1.0


def test_de_picks_distinct_parents(monkeypatch):
    np.random.seed(0)
    space = search.SearchSpace(5, 2, 1, [-5] * 2, [5] * 2)
    index = {id(agent): i for i, agent in enumerate(space.agents)}
    mutate = de.DE._mutate_agent
    picked = []

    def spy(self, *agents):
        picked.append([index[id(agent)] for agent in agents])
        return mutate(self, *agents)

    monkeypatch.setattr(de.DE, "_mutate_agent", spy)
    optimizer = de.DE()
    for _ in range(200):
        optimizer.update(space, Function(lambda x: np.sum(x**2)))

    assert all(len(set(agents)) == 4 for agents in picked)
    # Every other agent is picked as a parent of every agent
    pairs = {(agents[0], parent) for agents in picked for parent in agents[1:]}
    assert len(pairs) == 5 * 4


def test_de_update():
    def square(x):
        return np.sum(x**2)

    new_de = de.DE()

    search_space = search.SearchSpace(
        n_agents=10,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_de.update(search_space, square)


def _runner(optimizer, function, n_agents=10):
    space = search.SearchSpace(n_agents, 3, 1, [-5] * 3, [5] * 3)

    return Opytimizer(
        space, optimizer, function, enable_logging=False, show_progress=False
    )


def _assert_consistent(space):
    for agent in [*space.agents, space.best_agent]:
        assert np.isclose(np.sum(agent.position**2), agent.fit)
    assert space.best_agent.fit <= min(agent.fit for agent in space.agents)


def test_de_evaluates_one_trial_per_agent():
    np.random.seed(0)
    runner = _runner(de.DE(), Function(lambda x: np.sum(x**2)))
    runner.start(MaxIterations(20))

    assert runner.n_evals == 10 + 20 * 10
    _assert_consistent(runner.space)


def test_de_evaluates_agents_changed_outside_of_update():
    class Move(Callback):
        def on_evaluate_before(self, space, function):
            space.agents[0].position = space.agents[0].position + 0.5

    np.random.seed(0)
    runner = _runner(de.DE(), Function(lambda x: np.sum(x**2)))
    runner.start(MaxIterations(20), callbacks=[Move()])

    assert runner.n_evals == 10 + 20 * 11
    for agent in runner.space.agents[1:]:
        assert np.isclose(np.sum(agent.position**2), agent.fit)


def test_de_evaluates_again_with_another_function():
    np.random.seed(0)
    optimizer = de.DE()
    runner = _runner(optimizer, Function(lambda x: np.sum(x**2)))
    runner.start(MaxIterations(2))

    runner.function = Function(lambda x: np.sum(x**2) + 1.0)
    optimizer.evaluate(runner.space, runner.function)

    for agent in runner.space.agents:
        assert np.isclose(np.sum(agent.position**2) + 1.0, agent.fit)


def _tensor_variant(name):
    cls, backend = name.split("-")
    if backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("no CUDA device")
        except Exception:
            pytest.skip("no CUDA device")

    return getattr(de, cls), backend


@pytest.fixture(params=["DETensor-numpy", "DETensor-cupy", "DECuda-cupy"])
def variant(request):
    return _tensor_variant(request.param)


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _tensor_space(
    backend, n_agents=10, n_variables=3, n_dimensions=1, dtype="float64", seed=0
):
    env = Environment(backend, dtype)
    np.random.seed(seed)
    env.xp.random.seed(seed)

    return search.SearchSpace(
        n_agents,
        n_variables,
        1,
        [-5] * n_variables,
        [5] * n_variables,
        env=env,
        tensorized=True,
    )


def _trials(optimizer, space):
    """Trials created from the current population of the space."""
    X = space.X
    optimizer.update(space)
    trials = _to_numpy(space.X).copy()
    space.X, optimizer._population = X, None

    return trials


def _sphere(x):
    return (x**2).sum(axis=(1, 2))


def _tensor_runner(optimizer, space, function=_sphere):
    return Opytimizer(
        space,
        optimizer,
        Function(function),
        enable_logging=False,
        show_progress=False,
    )


@pytest.mark.parametrize("n_agents", [4, 5, 9])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_de_tensor_mutation(variant, n_agents, dtype):
    """With an identity population, a trial shows which parents were picked."""
    cls, backend = variant
    space = _tensor_space(backend, n_agents, n_agents, dtype=dtype)
    space.X[:] = space.env.xp.eye(n_agents, dtype=dtype)[:, :, None]
    optimizer = cls({"CR": 1.0, "F": 0.5})
    optimizer.compile(space)

    n_picked = np.zeros((3, n_agents, n_agents))
    n_generations = 600
    for _ in range(n_generations):
        trials = _trials(optimizer, space)[:, :, 0]
        for i, weight in enumerate((1.0, 0.5, -0.5)):
            # Exactly one agent is picked for each role, so they are distinct
            picked = trials == weight
            assert np.all(picked.sum(axis=1) == 1)
            n_picked[i] += picked
        assert np.all(np.count_nonzero(trials, axis=1) == 3)

    # The current agent is never picked, and the others are equally likely
    others = ~np.eye(n_agents, dtype=bool)
    assert np.all(n_picked[:, ~others] == 0)
    p = 1.0 / (n_agents - 1)
    tolerance = 5 * np.sqrt(p * (1 - p) / n_generations)
    assert np.all(np.abs(n_picked[:, others] / n_generations - p) < tolerance)


@pytest.mark.parametrize("CR", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("n_variables, n_dimensions", [(1, 1), (4, 1), (7, 3)])
def test_de_tensor_crossover(variant, CR, n_variables, n_dimensions):
    cls, backend = variant
    space = _tensor_space(backend, 400, n_variables)
    xp = space.env.xp
    space.n_dimensions = n_dimensions
    space.X = xp.random.random((400, n_variables, n_dimensions))
    optimizer = cls({"CR": CR})
    optimizer.compile(space)

    crossed = [_trials(optimizer, space) != _to_numpy(space.X) for _ in range(20)]
    crossed = np.concatenate(crossed)

    # The dimensions of a variable are crossed over together
    assert np.all(crossed == crossed[:, :, :1])
    crossed = crossed[:, :, 0]
    assert np.all(crossed.sum(axis=1) >= 1)
    if CR == 0:
        assert np.all(crossed.sum(axis=1) == 1)

    p = CR + (1 - CR) / n_variables
    tolerance = 5 * np.sqrt(p * (1 - p) / len(crossed))
    assert np.all(np.abs(crossed.mean(axis=0) - p) <= tolerance)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_de_tensor_keeps_the_better_solutions(variant, dtype):
    cls, backend = variant
    space = _tensor_space(backend, 50, 6, dtype=dtype)
    optimizer, function = cls(), Function(_sphere)
    optimizer.compile(space)
    optimizer.evaluate(space, function)

    n_improved = 0
    for _ in range(15):
        X, F = _to_numpy(space.X).copy(), _to_numpy(space.F).copy()
        optimizer.update(space)
        space.clip_by_bound()
        trials = _to_numpy(space.X).copy()
        trials_fit = _to_numpy(function(space.X, space.env.xp))
        optimizer.evaluate(space, function)

        improved = trials_fit < F
        n_improved += improved.sum()
        assert np.array_equal(
            _to_numpy(space.X), np.where(improved[:, None, None], trials, X)
        )
        assert np.array_equal(_to_numpy(space.F), np.where(improved, trials_fit, F))

        best = np.argmin(_to_numpy(space.F))
        assert _to_numpy(space.best_agent.fit) == _to_numpy(space.F)[best]
        assert np.array_equal(
            _to_numpy(space.best_agent.position), _to_numpy(space.X)[best]
        )

    assert 0 < n_improved < 15 * 50


def test_de_tensor_optimizes(variant):
    cls, backend = variant
    runner = _tensor_runner(cls(), _tensor_space(backend, 30))
    runner.start(MaxIterations(100))

    assert runner.n_evals == 30 + 100 * 30
    assert runner.space.best_agent.fit < 1e-6
    _assert_consistent(runner.space)


def test_de_tensor_is_reproducible(variant):
    cls, backend = variant
    X = []
    for seed in (1, 1, 2):
        runner = _tensor_runner(cls(), _tensor_space(backend, seed=seed))
        runner.start(MaxIterations(5))
        X.append(_to_numpy(runner.space.X))

    assert np.array_equal(X[0], X[1])
    assert not np.array_equal(X[0], X[2])


def test_de_tensor_stays_consistent_when_the_budget_is_exhausted(variant):
    cls, backend = variant
    runner = _tensor_runner(cls(), _tensor_space(backend))
    runner.function.budget = 35
    runner.start(MaxIterations(100))

    assert runner.n_evals == 30
    _assert_consistent(runner.space)


def test_de_tensor_replaces_invalid_agents(variant):
    cls, backend = variant
    space = _tensor_space(backend, 20)
    xp = space.env.xp

    def function(x):
        return xp.where(x[:, 0, 0] < 0, xp.nan, _sphere(x))

    runner = _tensor_runner(cls(), space, function)
    runner.start(MaxEvaluations(4000))

    assert np.all(np.isfinite(_to_numpy(space.F)))
    assert np.all(_to_numpy(space.X)[:, 0] >= 0)
    assert space.best_agent.fit < 1e-3


def test_de_tensor_accepts_integer_fitness(variant):
    cls, backend = variant
    space = _tensor_space(backend, 20, dtype="float32")
    xp = space.env.xp
    runner = _tensor_runner(
        cls(), space, lambda x: xp.floor(_sphere(x)).astype(xp.int64)
    )
    runner.start(MaxIterations(50))

    F = np.floor(np.sum(_to_numpy(space.X).astype(np.float64) ** 2, axis=(1, 2)))
    assert np.array_equal(_to_numpy(space.F), F)


@pytest.mark.parametrize("n_dimensions", [1, 4])
def test_de_tensor_requires_one_fitness_per_agent(variant, n_dimensions):
    cls, backend = variant
    space = HyperComplexSpace(
        20, 3, n_dimensions, 1, env=Environment(backend, "float32"), tensorized=True
    )

    # The dimensions are not reduced
    runner = _tensor_runner(cls(), space, lambda x: (x**2).sum(axis=1))
    with pytest.raises(e.SizeError):
        runner.start(MaxIterations(1))

    runner = _tensor_runner(cls(), space)
    runner.start(MaxIterations(5))
    assert space.F.shape == (20,)
    _assert_consistent(space)


def test_de_tensor_requires_four_agents(variant):
    cls, backend = variant
    with pytest.raises(e.ValueError):
        cls().compile(_tensor_space(backend, 3))


def test_de_cuda_requires_cupy():
    with pytest.raises(e.ValueError):
        de.DECuda().compile(_tensor_space("numpy"))


def test_de_cuda_saves_and_loads(tmp_path):
    cls, backend = _tensor_variant("DECuda-cupy")
    runner = _tensor_runner(cls(), _tensor_space(backend))
    runner.start(MaxIterations(3))
    runner.save(str(tmp_path / "de.pkl"))

    loaded = Opytimizer.load(str(tmp_path / "de.pkl"))
    loaded.start(MaxIterations(10))
    _assert_consistent(loaded.space)
