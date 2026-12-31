import importlib
import inspect
import pkgutil

import numpy as np
import pytest

import opytimizer.optimizers.single_objective as single_objective
from opytimizer import Opytimizer
from opytimizer.core import Function, MaxEvaluations, MaxIterations
from opytimizer.core.hyperheuristic import HyperHeuristic
from opytimizer.core.optimizer import Optimizer, TensorizedOptimizer
from opytimizer.hyperheuristics.selection import SelectionHyperHeuristic
from opytimizer.optimizers.multi_objective.evolutionary import KnEA
from opytimizer.optimizers.single_objective.evolutionary import DE, GA, HS, IWO
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace
from opytimizer.utils.callback import Callback, CallbackVessel, DiscreteSearchCallback


def _marking_optimizers():
    found = {}
    for module in pkgutil.walk_packages(
        single_objective.__path__, single_objective.__name__ + "."
    ):
        if module.ispkg:
            continue
        for name, cls in inspect.getmembers(
            importlib.import_module(module.name), inspect.isclass
        ):
            if (
                cls.__module__ == module.name
                and issubclass(cls, Optimizer)
                and not issubclass(cls, TensorizedOptimizer)
            ):
                if any(
                    "_mark_evaluated" in inspect.getsource(c.update)
                    for c in cls.__mro__
                    if "update" in vars(c)
                ):
                    found[name] = cls
    return found


OPTIMIZERS = _marking_optimizers()

# `agent.fit` of these optimizers is not the fitness of `agent.position`
PERSONAL_BEST = {"PSO", "SSD"}


class Mover(Optimizer):
    """Moves the agents and leaves their evaluation to `evaluate`."""

    def __init__(self):
        super().__init__()
        self.build({})

    def update(self, space):
        for agent in space.agents:
            agent.position = agent.position * np.random.uniform(0.5, 1.5)


def shifted(x):
    return float(np.sum((x - 0.3) ** 2) + np.sum(np.abs(x)))


def _runner(optimizer, function=None, n_agents=20):
    space = SearchSpace(n_agents, 4, 1, [-5] * 4, [5] * 4)

    return Opytimizer(
        space,
        optimizer,
        function or Function(shifted),
        enable_logging=False,
        show_progress=False,
    )


def _assert_consistent(space, pointer=shifted):
    for agent in [*space.agents, space.best_agent]:
        assert np.isclose(pointer(agent.position), agent.fit)


def _build(name):
    return OPTIMIZERS[name]({}) if name.endswith("CDO") else OPTIMIZERS[name]()


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
@pytest.mark.parametrize("seed", [0, 1])
def test_marked_agents_are_consistent(name, seed):
    if name == "ISA":
        pytest.skip("best agent takes its position from `local_position`")

    np.random.seed(seed)
    runner = _runner(_build(name), n_agents=100 if name == "LOA" else 20)
    n_iterations = 4 if name == "LOA" else 15

    for _ in range(3):
        runner.start(MaxIterations(runner.total_iterations + n_iterations))
        _assert_consistent(runner.space)


@pytest.mark.parametrize("optimizer, expected", [(GA, 16), (HS, 1), (DE, 20)])
def test_update_evaluations_are_not_repeated(optimizer, expected):
    np.random.seed(0)
    runner = _runner(optimizer())
    runner.start(MaxIterations(10))

    assert runner.n_evals == 20 + 10 * expected


def test_knea_evaluates_only_the_offspring():
    np.random.seed(0)

    def objectives(x):
        return np.array([np.sum(x**2), np.sum((x - 1) ** 2)])

    space = SearchSpace(
        20, 4, n_objectives=2, lower_bound=[-5] * 4, upper_bound=[5] * 4
    )
    runner = Opytimizer(
        space, KnEA(), Function(objectives), enable_logging=False, show_progress=False
    )
    runner.start(MaxIterations(10))

    assert runner.n_evals == 20 + 10 * 20
    for agent in space.agents:
        assert np.allclose(objectives(agent.position), agent.fit)


@pytest.mark.parametrize("hook", ["on_update_after", "on_evaluate_before"])
def test_agents_changed_by_callbacks_are_evaluated(hook):
    def move(self, space, *args):
        space.agents[3].position = space.agents[3].position * 0.5

    np.random.seed(0)
    runner = _runner(DE())
    runner.start(
        MaxIterations(10), callbacks=[type("Move", (Callback,), {hook: move})()]
    )

    assert runner.n_evals == 20 + 10 * 21
    _assert_consistent(runner.space)


@pytest.mark.parametrize(
    "hook", ["on_iteration_begin", "on_iteration_end", "on_update_before"]
)
def test_agents_changed_before_update_are_evaluated(hook):
    def move(self, *args):
        self.space.agents[3].position = self.space.agents[3].position * 0.5

    np.random.seed(0)
    runner = _runner(DE())
    callback = type("Move", (Callback,), {hook: move})()
    callback.space = runner.space
    runner.start(MaxIterations(10), callbacks=[callback])

    if hook != "on_iteration_end":
        _assert_consistent(runner.space)
        assert runner.n_evals == 20 + 10 * 40
    else:
        assert runner.n_evals == 20 + 20 + 9 * 40


def test_discrete_search_callback():
    np.random.seed(0)
    allowed = [np.arange(-5, 6)] * 4
    runner = _runner(DE())
    runner.start(MaxIterations(10), callbacks=[DiscreteSearchCallback(allowed)])

    _assert_consistent(runner.space)


def test_callbacks_that_only_read_do_not_add_evaluations():
    class Read(Callback):
        def on_update_after(self, *args):
            pass

        def on_iteration_end(self, *args):
            pass

    np.random.seed(0)
    runner = _runner(DE())
    runner.start(MaxIterations(10), callbacks=[Read()])

    assert runner.n_evals == 20 + 10 * 20


def test_callback_vessel_overrides():
    vessel = CallbackVessel([Callback(), DiscreteSearchCallback([])])

    assert vessel.overrides("on_evaluate_before")
    assert not vessel.overrides("on_update_after", "on_iteration_end")
    assert not CallbackVessel(None).overrides("on_evaluate_before")


@pytest.mark.parametrize(
    "hyperheuristic",
    [
        lambda opts: HyperHeuristic(opts, lambda agents: min(a.fit for a in agents)),
        lambda opts: SelectionHyperHeuristic(
            optimizers=opts,
            performance_metric=lambda agents: min(a.fit for a in agents),
            selection_interval=1,
        ),
    ],
)
@pytest.mark.parametrize("seed", range(3))
def test_hyperheuristic_switches(hyperheuristic, seed):
    class Check(Callback):
        def on_evaluate_after(self, space, function):
            _assert_consistent(space)

    np.random.seed(seed)
    optimizers = [Mover(), DE(), GA(), Mover(), HS()]
    runner = _runner(hyperheuristic(optimizers))
    runner.start(MaxIterations(40), callbacks=[Check()])


def test_marks_are_discarded_by_the_next_update():
    # PSO has its own `evaluate`, which does not consume the marks left by DE
    np.random.seed(0)
    runner = _runner(HyperHeuristic([DE(), PSO(), PSO()], lambda agents: 0.0))
    runner.start(MaxIterations(3))

    assert runner.space._evaluated is None


def test_run_without_new_evaluations_still_stops():
    # A converged population does not produce any seed
    np.random.seed(0)
    runner = _runner(IWO({"min_seeds": 0}), Function(lambda x: 1.0))
    runner.start(MaxEvaluations(200))

    assert runner.n_evals == 200


def test_another_function_is_evaluated_again():
    np.random.seed(0)
    optimizer, function = DE(), Function(shifted)
    space = _runner(optimizer).space

    optimizer.evaluate(space, function)
    optimizer.update(space, function)
    optimizer.evaluate(space, Function(lambda x: shifted(x) + 1.0))

    for agent in space.agents:
        assert np.isclose(shifted(agent.position) + 1.0, agent.fit)
