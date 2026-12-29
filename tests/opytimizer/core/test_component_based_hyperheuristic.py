import random

import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Function, MaxIterations
from opytimizer.hyperheuristics.generation import ComponentBasedHyperHeuristic
from opytimizer.spaces import SearchSpace

LOWER, UPPER = [-5.0, 0.0, 100.0], [5.0, 1.0, 200.0]
OPTIMUM = np.array([1.0, 0.5, 150.0])


def _function(x):
    scale = np.array(UPPER) - np.array(LOWER)
    return float(np.sum(((np.ravel(x) - OPTIMUM) / scale) ** 2))


def _space(n_agents=10, n_variables=3):
    return SearchSpace(
        n_agents, n_variables, 1, LOWER[:n_variables], UPPER[:n_variables]
    )


def _runner(hyperheuristic, function=None, **kwargs):
    function = function or Function(_function)
    return Opytimizer(_space(**kwargs), hyperheuristic, function, show_progress=False)


@pytest.fixture(autouse=True)
def seed():
    random.seed(0)
    np.random.seed(0)


@pytest.mark.parametrize("n_agents", [1, 2, 9, 10])
def test_run_improves_and_counts_the_evaluations(n_agents):
    hyperheuristic = ComponentBasedHyperHeuristic(population_size=6)
    runner = _runner(hyperheuristic, n_agents=n_agents)
    initial = min(_function(agent.position) for agent in runner.space.agents)
    runner.start(MaxIterations(10))

    space = runner.space
    assert space.best_agent.fit < initial
    assert np.isclose(space.best_agent.fit, _function(space.best_agent.position))
    assert len(space.agents) == n_agents
    for agent in space.agents:
        assert np.isclose(agent.fit, _function(agent.position))
        assert np.all(agent.position.ravel() >= LOWER)
        assert np.all(agent.position.ravel() <= UPPER)

    # Initial agents, 5 generations of each algorithm, and the initialization ones
    assert runner.n_evals == n_agents * (1 + 10 * 6 * 5 + 6)


def test_current_agents_never_get_worse():
    history = []

    def metric(agents):
        return min(agent.fit for agent in agents)

    hyperheuristic = ComponentBasedHyperHeuristic(
        population_size=4, performance_metric=metric
    )
    runner = _runner(hyperheuristic)
    for _ in range(15):
        runner.start(MaxIterations(1))
        history.append(metric(runner.space.agents))

    assert history == sorted(history, reverse=True)


def test_algorithm_fitness_and_statistics():
    hyperheuristic = ComponentBasedHyperHeuristic(population_size=5)
    _runner(hyperheuristic).start(MaxIterations(4))
    stats = hyperheuristic.get_component_statistics()

    assert np.isfinite(stats["average_fitness"])
    assert len(stats["fitness_history"]) == 4
    assert stats["best_fitness"] < 0
    assert set(stats["best_algorithm"]["algorithm"]) == set(hyperheuristic.components)


def test_custom_components():
    calls = []

    def selection(agents):
        calls.append("selection")
        return sorted(agents, key=lambda x: x.fit)[: len(agents) // 2]

    def crossover(parent1, parent2):
        calls.append("crossover")
        # The own positions of the parents should not be changed by the mutation
        return parent1.position, parent2.position

    def mutation(agent):
        calls.append("mutation")
        agent.position += np.random.normal(0, 0.1, agent.position.shape)

    hyperheuristic = ComponentBasedHyperHeuristic(
        {"selection": [selection], "crossover": [crossover], "mutation": [mutation]},
        population_size=3,
    )
    runner = _runner(hyperheuristic, n_agents=8)
    runner.start(MaxIterations(2))

    assert [calls.count(c) for c in ("selection", "crossover", "mutation")] == [
        2 * 3 * 5,
        2 * 3 * 5 * 4,
        2 * 3 * 5 * 8,
    ]
    for agent in runner.space.agents:
        assert np.isclose(agent.fit, _function(agent.position))


def test_errors_of_the_components_are_not_hidden():
    def mutation(agent):
        raise RuntimeError("broken component")

    hyperheuristic = ComponentBasedHyperHeuristic({"mutation": [mutation]})
    with pytest.raises(RuntimeError, match="broken component"):
        _runner(hyperheuristic).start(MaxIterations(1))

    hyperheuristic = ComponentBasedHyperHeuristic(
        {"replacement": [lambda parents, offspring: offspring[:-1]]}
    )
    with pytest.raises(e.SizeError):
        _runner(hyperheuristic).start(MaxIterations(1))


def test_budget_is_respected():
    runner = _runner(
        ComponentBasedHyperHeuristic(population_size=4),
        Function(_function, budget=333),
    )
    runner.start(MaxIterations(100))

    assert runner.n_evals == 333
    for agent in runner.space.agents:
        assert np.isclose(agent.fit, _function(agent.position))


def test_multi_objective_space_is_rejected():
    space = SearchSpace(4, 2, 2, [0.0] * 2, [1.0] * 2)
    with pytest.raises(e.ValueError):
        Opytimizer(
            space, ComponentBasedHyperHeuristic(), Function(lambda x: [0.0, 1.0])
        )


@pytest.mark.parametrize(
    "component",
    ["_random_initialization", "_uniform_initialization", "_gaussian_initialization"],
)
def test_initializations_respect_the_bounds(component):
    space = _space()
    before = np.array([agent.position for agent in space.agents])
    getattr(ComponentBasedHyperHeuristic(), component)(space)
    after = np.array([agent.position for agent in space.agents])

    assert after.shape == before.shape
    assert not np.allclose(after, before)
    assert np.all(after[..., 0] >= LOWER) and np.all(after[..., 0] <= UPPER)


def test_swap_mutation_exchanges_two_variables():
    agent = _space().agents[0]
    before = agent.position.copy()
    ComponentBasedHyperHeuristic()._swap_mutation(agent, mutation_rate=1.0)

    assert np.sum(agent.position != before) == 2
    assert np.array_equal(np.sort(agent.position, axis=0), np.sort(before, axis=0))


def test_uniform_mutation_samples_within_the_bounds():
    agent = _space().agents[0]
    before = agent.position.copy()
    ComponentBasedHyperHeuristic()._uniform_mutation(agent, mutation_rate=1.0)

    assert np.all(agent.position != before)
    assert np.all(agent.position.ravel() >= LOWER)
    assert np.all(agent.position.ravel() <= UPPER)


def test_single_variable_and_small_populations():
    hyperheuristic = ComponentBasedHyperHeuristic(population_size=2)
    runner = _runner(
        hyperheuristic,
        Function(lambda x: float(x[0, 0] ** 2)),
        n_agents=2,
        n_variables=1,
    )
    runner.start(MaxIterations(20))

    assert np.isfinite(runner.space.best_agent.fit)


@pytest.mark.parametrize("rate, expected", [(0.0, 0), (1.0, 1)])
def test_rates_control_the_evolution(rate, expected, monkeypatch):
    hyperheuristic = ComponentBasedHyperHeuristic(
        population_size=10, crossover_rate=0.0, mutation_rate=rate
    )
    hyperheuristic.compile(_space())
    for individual in hyperheuristic.population:
        individual["fitness"] = 0.0
    hyperheuristic._evolve_population()

    # Everyone but the elite is mutated according to the rate
    assert [i["age"] for i in hyperheuristic.population] == [0] + [expected] * 9
