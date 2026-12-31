import numpy as np

from opytimizer import Opytimizer
from opytimizer.core import Function, MaxIterations
from opytimizer.optimizers.single_objective.evolutionary import de
from opytimizer.spaces import search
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
