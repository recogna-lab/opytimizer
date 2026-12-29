from types import SimpleNamespace

import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Function, MaxIterations
from opytimizer.core.hyperheuristic import HyperHeuristic
from opytimizer.core.optimizer import Optimizer
from opytimizer.hyperheuristics import selection_strategy
from opytimizer.hyperheuristics.adaptation_mechanism import (
    AdaptiveParameterControl,
    ParameterAdaptation,
    PopulationAdaptation,
)
from opytimizer.hyperheuristics.adaptive import AdaptiveHyperHeuristic
from opytimizer.hyperheuristics.generation import ComponentBasedHyperHeuristic
from opytimizer.hyperheuristics.hybrid import HybridHyperHeuristic
from opytimizer.hyperheuristics.selection import SelectionHyperHeuristic
from opytimizer.hyperheuristics.selection_strategy import (
    ChoiceFunction,
    GreedySelection,
    MultiArmedBandit,
    RandomDescent,
    SelectionStrategy,
    SimulatedAnnealingSelection,
)
from opytimizer.spaces import SearchSpace


class _Writer(Optimizer):
    """Moves every agent to a value that identifies the optimizer."""

    value = 0.0

    def __init__(self, events):
        super().__init__()
        self.events = events
        self.built = True

    def evaluate(self, space, function):
        self.events.append(("evaluate", type(self).__name__))
        super().evaluate(space, function)

    def update(self, space):
        self.events.append(("update", type(self).__name__))
        for agent in space.agents:
            agent.position[:] = self.value


class One(_Writer):
    value = 1.0


class Two(_Writer):
    value = 2.0


class Three(_Writer):
    value = 3.0


class RoundRobin(SelectionStrategy):
    def __init__(self):
        super().__init__()
        self.n_calls = 0

    def select(self, optimizers, performance_history):
        self.n_calls += 1
        return optimizers[self.n_calls % len(optimizers)]


def _metric(agents):
    return float(np.mean([agent.fit for agent in agents]))


def _runner(hyperheuristic):
    space = SearchSpace(4, 2, 1, [0.0] * 2, [10.0] * 2)
    function = Function(lambda x: float(np.mean(x)))
    return Opytimizer(space, hyperheuristic, function, show_progress=False)


SWITCHING = [
    lambda opts: HyperHeuristic(opts, _metric),
    lambda opts: SelectionHyperHeuristic(opts, RoundRobin(), _metric),
    lambda opts: SelectionHyperHeuristic(
        opts, RoundRobin(), _metric, selection_interval=3
    ),
    lambda opts: HybridHyperHeuristic(
        opts, RoundRobin(), performance_metric=_metric, adaptation_interval=100
    ),
]


@pytest.mark.parametrize("build", SWITCHING)
def test_performance_is_credited_to_the_optimizer_that_updated(build):
    hyperheuristic = build([One([]), Two([]), Three([])])
    _runner(hyperheuristic).start(MaxIterations(18))

    # The fitness of a population is the value written by the optimizer
    history = hyperheuristic.performance_history
    for optimizer in hyperheuristic.optimizers:
        assert history[type(optimizer).__name__] == pytest.approx([optimizer.value] * 6)


def test_adaptive_hyperheuristic_credits_its_optimizer():
    hyperheuristic = AdaptiveHyperHeuristic(
        [Two([])], performance_metric=_metric, adaptation_interval=100
    )
    _runner(hyperheuristic).start(MaxIterations(5))

    assert hyperheuristic.performance_history["Two"] == pytest.approx([2.0] * 5)


@pytest.mark.parametrize("build", SWITCHING)
def test_optimizers_evaluate_the_population_before_updating_it(build):
    events = []
    _runner(build([One(events), Two(events), Three(events)])).start(MaxIterations(12))

    for previous, current in zip(events, events[1:]):
        if current[0] == "update":
            assert previous == ("evaluate", current[1])


def test_initial_population_is_not_credited_in_a_new_task():
    hyperheuristic = HyperHeuristic([One([]), Two([])], _metric)
    _runner(hyperheuristic).start(MaxIterations(2))
    _runner(hyperheuristic).start(MaxIterations(2))

    assert hyperheuristic.performance_history["One"] == pytest.approx([1.0] * 2)
    assert hyperheuristic.performance_history["Two"] == pytest.approx([2.0] * 2)


# Lower is better: `One` improves up to its last value, `Two` gets worse
HISTORY = {"One": [3.0, 2.0, 1.0], "Two": [10.0, 20.0, 30.0]}


@pytest.fixture
def exploit(monkeypatch):
    monkeypatch.setattr(selection_strategy.random, "random", lambda: 1.0)


@pytest.mark.parametrize(
    "strategy",
    [ChoiceFunction(), GreedySelection(), SimulatedAnnealingSelection()],
)
@pytest.mark.parametrize("offset", [0.0, -100.0])
def test_strategies_select_the_lowest_performance(strategy, offset, exploit):
    optimizers = [Two([]), One([])]
    history = {name: [v + offset for v in values] for name, values in HISTORY.items()}

    assert strategy.select(optimizers, history) is optimizers[1]


def test_multi_armed_bandit_prefers_the_lowest_performance():
    optimizers = [Two([]), One([])]
    bandit = MultiArmedBandit(exploration_constant=0.1)
    selected = [bandit.select(optimizers, HISTORY) for _ in range(10)]

    # Each optimizer is tried once before the comparison
    assert set(selected[:2]) == set(optimizers)
    assert selected[2:] == [optimizers[1]] * 8


def test_multi_armed_bandit_still_explores():
    optimizers = [Two([]), One([])]
    bandit = MultiArmedBandit(exploration_constant=10.0)
    history = {"One": [0.0], "Two": [1.0]}
    selected = [bandit.select(optimizers, history) for _ in range(50)]

    assert 2 < selected.count(optimizers[0]) < selected.count(optimizers[1])


@pytest.mark.parametrize("value", [5.0, -5.0])
def test_choice_function_tries_new_optimizers_first(value):
    optimizers = [One([]), Two([])]

    assert ChoiceFunction().select(optimizers, {"One": [value]}) is optimizers[1]


def test_greedy_selection_uses_the_best_value_of_each_optimizer():
    optimizers = [One([]), Two([])]
    history = {"One": [5.0, 5.0], "Two": [9.0, 1.0]}

    assert GreedySelection().select(optimizers, history) is optimizers[1]


def test_random_descent_rejects_only_worse_performance(monkeypatch, exploit):
    monkeypatch.setattr(selection_strategy.random, "choice", lambda opts: opts[1])
    optimizers = [One([]), Two([])]

    for last, expected in ((1.0, optimizers[0]), (9.0, optimizers[1])):
        strategy = RandomDescent()
        strategy.last_performance = last
        assert strategy.select(optimizers, {"One": [5.0]}) is expected


def test_random_descent_ignores_an_empty_history(exploit):
    strategy = RandomDescent()
    strategy.select([One([]), Two([])], {"One": [], "Two": []})

    assert strategy.last_performance is None


@pytest.mark.parametrize(
    "mechanism, parameter, improving, worsening",
    [
        (ParameterAdaptation(adaptation_rate=0.1), "w", 0.55, 0.45),
        (AdaptiveParameterControl(adaptation_window=10), "w", 0.5, 0.55),
        (PopulationAdaptation(), "n_agents", 60, 45),
    ],
)
def test_mechanisms_recognize_an_improvement(
    mechanism, parameter, improving, worsening
):
    optimizer = One([])
    optimizer.w, optimizer.n_agents = 0.5, 50
    history = [float(i) for i in range(10, 0, -1)]

    for values, expected in ((history, improving), (history[::-1], worsening)):
        adapted = mechanism.adapt(optimizer, values, 10)
        assert adapted[parameter] == pytest.approx(expected)


def test_best_performance_is_the_lowest():
    hyperheuristic = HyperHeuristic([One([]), Two([])], _metric)
    hyperheuristic.performance_history = HISTORY

    assert hyperheuristic.get_best_performance("One") == 1.0
    assert hyperheuristic.get_best_performance("Two") == 10.0


@pytest.mark.parametrize("component", ["_roulette_selection", "_rank_selection"])
@pytest.mark.parametrize("offset", [0.0, -5.0])
def test_component_selections_favor_the_lowest_fitness(component, offset):
    selection_strategy.random.seed(0)
    agents = [SimpleNamespace(fit=float(i) + offset) for i in range(10)]
    select = getattr(ComponentBasedHyperHeuristic(), component)
    selected = [agent.fit - offset for _ in range(100) for agent in select(agents)]

    # A uniform selection has an average of 4.5
    assert np.mean(selected) < 3.5
