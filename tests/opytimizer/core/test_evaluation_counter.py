import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.benchmarks import DTLZ2, Sphere
from opytimizer.core import Function, MaxEvaluations, MaxIterations
from opytimizer.functions import ConstrainedFunction, WeightedFunction
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2, NSGA2Tensor
from opytimizer.optimizers.single_objective.evolutionary import (
    DE,
    LSHADE,
    LSRTDE,
    DETensor,
    LSHADETensor,
    LSRTDETensor,
)
from opytimizer.optimizers.single_objective.swarm import PSO, PSOTensor
from opytimizer.spaces import HyperComplexSpace, SearchSpace
from opytimizer.utils.exception import BudgetExhausted

N_AGENTS = 10


class Counter:
    """Counts the solutions that are really evaluated."""

    def __init__(self, problem):
        self.problem = problem
        self.n = 0

    def __call__(self, x):
        out = self.problem(x)
        n_objectives = self.problem.n_objectives
        self.n += int(np.size(out)) // n_objectives
        return out


def _runner(optimizer, function, problem, tensorized=False):
    space = SearchSpace(
        N_AGENTS,
        problem.n_variables,
        problem.n_objectives,
        problem.lower_bound,
        problem.upper_bound,
        tensorized=tensorized,
    )
    return Opytimizer(
        space, optimizer, function, enable_logging=False, show_progress=False
    )


@pytest.mark.parametrize(
    "optimizer, tensorized",
    [
        (PSO, False),
        (DE, False),
        (LSHADE, False),
        (LSRTDE, False),
        (PSOTensor, True),
        (DETensor, True),
        (LSHADETensor, True),
        (LSRTDETensor, True),
    ],
)
def test_counter_matches_real_evaluations(optimizer, tensorized):
    problem = Sphere(n_variables=3)
    counter = Counter(problem)
    runner = _runner(optimizer(), Function(counter), problem, tensorized)
    runner.start(MaxIterations(5))

    assert runner.n_evals == counter.n
    assert runner.n_evals > 5 * 4


@pytest.mark.parametrize("optimizer, tensorized", [(NSGA2, False), (NSGA2Tensor, True)])
def test_counter_multi_objective(optimizer, tensorized):
    problem = DTLZ2(n_variables=12, n_objectives=3)
    counter = Counter(problem)
    runner = _runner(optimizer(), Function(counter), problem, tensorized)
    runner.start(MaxIterations(5))

    assert runner.n_evals == counter.n == 6 * N_AGENTS


def test_counter_restarts_at_every_start():
    problem = Sphere(n_variables=3)
    runner = _runner(PSO(), Function(problem), problem)
    runner.start(MaxIterations(2))
    assert runner.n_evals == 3 * N_AGENTS

    runner.start(MaxIterations(3))
    assert runner.n_evals == 2 * N_AGENTS


def test_max_evaluations_includes_initial_population():
    problem = Sphere(n_variables=3)
    runner = _runner(PSO(), Function(problem), problem)
    runner.start(MaxEvaluations(50))

    assert runner.n_evals == 50
    assert runner.total_iterations == 4


def test_hyper_complex_solution_counts_once():
    function = Function(lambda x: np.sum(x**2))
    space = HyperComplexSpace(N_AGENTS, 3, 4, 1)
    runner = Opytimizer(
        space, PSO(), function, enable_logging=False, show_progress=False
    )
    runner.start(MaxIterations(2))

    assert runner.n_evals == 3 * N_AGENTS


@pytest.mark.parametrize(
    "function",
    [
        ConstrainedFunction(lambda x: np.sum(x**2), [lambda x: True]),
        WeightedFunction([lambda x: np.sum(x**2), lambda x: np.sum(x)], [0.5, 0.5]),
    ],
)
def test_function_subclasses_count(function):
    runner = _runner(PSO(), function, Sphere(n_variables=3))
    runner.start(MaxEvaluations(30))

    assert runner.n_evals == 30


@pytest.mark.parametrize(
    "optimizer, tensorized", [(PSO, False), (DE, False), (PSOTensor, True)]
)
def test_budget_is_never_exceeded(optimizer, tensorized):
    problem = Sphere(n_variables=3)
    counter = Counter(problem)
    function = Function(counter, budget=35)
    runner = _runner(optimizer(), function, problem, tensorized)
    runner.start(MaxIterations(100))

    assert runner.n_evals == counter.n
    assert counter.n == (30 if tensorized else 35)

    best = runner.space.best_agent
    value = float(problem(np.asarray(best.position).reshape(-1)))
    assert np.isclose(value, float(np.asarray(best.fit).reshape(-1)[0]))


@pytest.mark.parametrize("optimizer, tensorized", [(NSGA2, False), (NSGA2Tensor, True)])
def test_budget_keeps_front_consistent(optimizer, tensorized):
    problem = DTLZ2(n_variables=12, n_objectives=3)
    counter = Counter(problem)
    function = Function(counter, budget=35)
    runner = _runner(optimizer(), function, problem, tensorized)
    runner.start(MaxIterations(100))

    assert counter.n <= 35
    front = runner.space.pareto_front
    if isinstance(front, tuple):
        solutions = zip(*front)
    else:
        solutions = [(a.position, a.fit) for a in front]
    for x, fit in solutions:
        np.testing.assert_allclose(
            problem(np.asarray(x).reshape(-1)), np.asarray(fit).reshape(-1), rtol=1e-5
        )


def test_budget_smaller_than_the_population():
    problem = Sphere(n_variables=3)
    runner = _runner(PSO(), Function(problem, budget=5), problem)

    with pytest.raises(BudgetExhausted):
        runner.start(MaxIterations(1))
