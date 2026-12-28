import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.math.aggregation import PBI, WeightedSum
from opytimizer.math.metrics import HV
from opytimizer.optimizers.multi_objective.evolutionary import MOEAD_OnePlusOneCMA
from opytimizer.spaces import SearchSpace
from opytimizer.utils import exception as e
from opytimizer.utils.reference_vectors import das_dennis

LB, UB = np.array([-5.0, 0.0, 10.0]), np.array([5.0, 1.0, 30.0])


def _bi_sphere(x):
    """Two spheres in the unit box; the Pareto set is the segment of centers."""
    u = (x.ravel() - LB) / (UB - LB)
    return np.array([np.sum((u - 0.25) ** 2), np.sum((u - 0.75) ** 2)])


def _runner(pointer=_bi_sphere, partitions=19, **kwargs):
    weights, n_agents = das_dennis(2, partitions)
    kwargs.setdefault("weight_vectors", weights)
    space = SearchSpace(n_agents, 3, 2, LB, UB, env=Environment("numpy", "float64"))

    return Opytimizer(
        space,
        MOEAD_OnePlusOneCMA(**kwargs),
        Function(pointer),
        enable_logging=False,
        show_progress=False,
    )


def _reference_step(state, y, success):
    """Alg. 1 of the paper for a single solver, with an explicit covariance."""
    r, p, C, sigma = state
    n = len(p)
    c_p, c, d = 2 / (n + 2), 2 / (n**2 + 6), 1 + n / 2

    r = (1 - 1 / 12) * r + success / 12
    if success:
        if r >= 0.44:
            p = (1 - c_p) * p
            C = (1 - c) * C + c * np.outer(p, p) + c * c_p * (2 - c_p) * C
        else:
            p = (1 - c_p) * p + np.sqrt(c_p * (2 - c_p)) * y
            C = (1 - c) * C + c * np.outer(p, p)
    sigma = sigma * np.exp((r - 2 / 11) / (1 - 2 / 11) / d)

    return r, p, C, sigma


def test_moead_one_plus_one_cma_params():
    opt = MOEAD_OnePlusOneCMA()
    assert opt.penalty == 1e-6
    assert isinstance(opt.decomposition_function, PBI)

    assert MOEAD_OnePlusOneCMA(params={"penalty": 1}).penalty == 1

    with pytest.raises(e.TypeError):
        MOEAD_OnePlusOneCMA(penalty="a")
    with pytest.raises(e.ValueError):
        MOEAD_OnePlusOneCMA(penalty=-1)


def test_moead_one_plus_one_cma_compile():
    opt = _runner().optimizer

    # Table I of the paper, for n = 3
    np.testing.assert_allclose(
        [opt.c_r, opt.c_p, opt.c_cov, opt.damping], [1 / 12, 2 / 5, 2 / 15, 2.5]
    )
    assert np.all(opt.steps == 10.0) and np.all(opt.r == 0.44)
    assert np.all(opt.p == 0) and np.all(opt.A == np.eye(3))

    with pytest.raises(e.SizeError):
        _runner(weight_vectors=None)
    with pytest.raises(e.SizeError):
        _runner(weight_vectors=das_dennis(2, 5)[0])


def test_moead_one_plus_one_cma_matches_algorithm_1():
    rng = np.random.default_rng(0)
    opt = _runner().optimizer
    states = [(0.44, np.zeros(3), np.eye(3), 10.0) for _ in range(20)]
    stalled = 0

    for k in range(400):
        y = np.einsum("nij,nj->ni", opt.A, rng.standard_normal((20, 3)))
        # High and low success rates, so that both branches are visited
        success = rng.random(20) < (0.7 if (k // 50) % 2 else 0.15)
        opt._update_solvers(y, success)
        states = [_reference_step(s, *args) for s, *args in zip(states, y, success)]
        stalled += np.sum(success & (opt.r >= 0.44))

    assert 100 < stalled < 0.9 * 8000
    for i, (r, p, C, sigma) in enumerate(states):
        np.testing.assert_allclose(opt.r[i], r)
        np.testing.assert_allclose(opt.p[i], p)
        np.testing.assert_allclose(opt.A[i] @ opt.A[i].T, C, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(opt.steps[i], sigma)
        np.testing.assert_allclose(opt.A[i] @ opt.A_inv[i], np.eye(3), atol=1e-9)


def test_moead_one_plus_one_cma_injection():
    opt = _runner(partitions=2, decomposition_function=PBI()).optimizer
    opt.z = np.zeros(2)
    means, F = np.zeros((3, 3)), np.array([[0.1, 2.0], [1.0, 1.0], [2.0, 0.1]])
    X = np.arange(1.0, 10.0).reshape(3, 3)

    # The three offspring belong to the central subproblem and the last is the best
    F_new = np.array([[0.9, 0.9], [0.8, 0.9], [0.5, 0.5]])
    opt._inject(means, F, X, F_new)

    np.testing.assert_array_equal(means, [[0, 0, 0], X[2], [0, 0, 0]])
    np.testing.assert_array_equal(F, [[0.1, 2.0], [0.5, 0.5], [2.0, 0.1]])

    # Offspring that do not improve their subproblem are not injected
    opt._inject(means, F, X, np.full((3, 2), 0.7))
    np.testing.assert_array_equal(means[1], X[2])


def test_moead_one_plus_one_cma_injection_uses_cosine_distance():
    opt = _runner(partitions=4).optimizer
    opt.z = np.zeros(2)
    means, F = np.zeros((5, 3)), np.full((5, 2), 100.0)

    # Offspring exactly along the weight vectors, in reverse order
    opt._inject(means, F, np.arange(15.0).reshape(5, 3), opt.weight_vectors[::-1] * 3)

    np.testing.assert_allclose(F, opt.weight_vectors * 3)
    np.testing.assert_array_equal(means, np.arange(15.0).reshape(5, 3)[::-1])


def test_moead_one_plus_one_cma_evaluations_and_elitism():
    np.random.seed(0)
    positions = []

    def function(x):
        positions.append(x.ravel().copy())
        return _bi_sphere(x)

    runner = _runner(function, decomposition_function=WeightedSum())
    space, opt = runner.space, runner.optimizer
    history = []
    original = opt.update

    def update(space, function):
        original(space, function)
        history.append(opt._aggregate(np.array([agent.fit for agent in space.agents])))

    opt.update = update
    runner.start(MaxIterations(30))

    # Initial means and one evaluation per subproblem in each generation
    assert runner.n_evals == len(positions) == 31 * 20
    assert np.all(positions >= LB) and np.all(positions <= UB)
    fits = [_bi_sphere(x) for x in positions]
    np.testing.assert_allclose(opt.z, np.min(fits, axis=0))
    for agent in space.agents:
        np.testing.assert_allclose(agent.fit, _bi_sphere(agent.position))

    # Means never get worse on their own subproblem
    assert np.all(np.diff(history, axis=0) <= 0)


def test_moead_one_plus_one_cma_penalty():
    # A constant function never improves; out of bounds it is only penalized
    np.random.seed(0)
    runner = _runner(lambda x: np.ones(2))
    before = [agent.position.copy() for agent in runner.space.agents]
    runner.start(MaxIterations(5))

    for agent, position in zip(runner.space.agents, before):
        np.testing.assert_array_equal(agent.position, position)
    assert np.all(runner.optimizer.r < 0.44) and np.all(runner.optimizer.steps < 20)


def test_moead_one_plus_one_cma_convergence():
    np.random.seed(0)
    runner = _runner(partitions=49)
    runner.start(MaxIterations(150))

    t = np.linspace(0, 1, 2001)
    front = 0.75 * np.stack([t**2, (1 - t) ** 2], axis=1)
    fits = np.array([agent.fit for agent in runner.space.agents])
    hv = HV([1.0, 1.0])

    assert hv(fits) > 0.97 * hv(front)


def test_moead_one_plus_one_cma_long_run_is_stable():
    np.random.seed(0)
    runner = _runner(partitions=5)
    runner.start(MaxIterations(3000))
    opt = runner.optimizer

    for value in (opt.A, opt.A_inv, opt.p, opt.steps):
        assert np.all(np.isfinite(value))
    identity = np.broadcast_to(np.eye(3), (6, 3, 3))
    np.testing.assert_allclose(opt.A @ opt.A_inv, identity, atol=1e-6)
