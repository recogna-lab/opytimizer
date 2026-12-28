import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.math.metrics import HV
from opytimizer.optimizers.multi_objective.evolutionary import MOEAD_CMAES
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
        MOEAD_CMAES(**kwargs),
        Function(pointer),
        enable_logging=False,
        show_progress=False,
    )


def _reference_cma(mean, X, sigma, mu, generations):
    """Textbook CMA-ES (Hansen, 2006) for a single distribution.

    `X` maps each generation to its offspring, already ranked.
    """
    d = len(mean)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w**2)
    cs = (mueff + 2) / (d + mueff + 5)
    ds = 1 + 2 * max(0, np.sqrt((mueff - 1) / (d + 1)) - 1) + cs
    cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
    c1 = 2 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff))
    chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d**2))

    C, ps, pc = np.eye(d), np.zeros(d), np.zeros(d)
    for g in range(generations):
        old = mean
        mean = w @ X[g][:mu]
        vals, B = np.linalg.eigh(C)
        step = (mean - old) / sigma
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (
            B @ ((B.T @ step) / np.sqrt(vals))
        )
        norm = np.linalg.norm(ps)
        hs = norm / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (d + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * step
        rank_mu = sum(
            w[i] * np.outer(X[g][i] - old, X[g][i] - old) / sigma**2
            for i in range(mu)
        )
        C = (
            (1 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
            + cmu * rank_mu
        )
        sigma *= np.exp(min(1, cs / ds * (norm / chi - 1)))

    return mean, sigma**2 * C


def test_moead_cmaes_params():
    opt = MOEAD_CMAES()
    assert (opt.mu, opt.sigma, opt.nr, opt.neighborhood_prob) == (10, 0.3, 2, 0.9)
    assert opt.neighborhood_size == 20

    opt = MOEAD_CMAES(params={"mu": 5, "sigma": 0.1, "neighborhood_size": 8})
    assert (opt.mu, opt.sigma, opt.neighborhood_size) == (5, 0.1, 8)


@pytest.mark.parametrize(
    "name, value, error",
    [
        ("mu", 2.5, e.TypeError),
        ("mu", 1, e.ValueError),
        ("sigma", "a", e.TypeError),
        ("sigma", 0, e.ValueError),
    ],
)
def test_moead_cmaes_invalid_params(name, value, error):
    with pytest.raises(error):
        MOEAD_CMAES(params={name: value})


def test_moead_cmaes_compile_validation():
    with pytest.raises(e.SizeError):
        _runner(weight_vectors=None)
    with pytest.raises(e.SizeError):
        _runner(weight_vectors=das_dennis(2, 5)[0])
    with pytest.raises(e.ValueError):
        _runner(mu=21)


def test_moead_cmaes_initial_population():
    np.random.seed(0)
    runner = _runner(sigma=0.01)
    before = np.array([a.position.ravel() for a in runner.space.agents])

    runner.optimizer.evaluate(runner.space, runner.function)

    after = np.array([a.position.ravel() for a in runner.space.agents])
    offset = (after - before) / (UB - LB)

    # Samples lie around the initial positions, with the same relative deviation
    np.testing.assert_allclose(runner.optimizer.mean, (before - LB) / (UB - LB))
    assert np.all(offset.std(axis=0) > 0.003) and np.all(offset.std(axis=0) < 0.03)

    for agent in runner.space.agents:
        np.testing.assert_allclose(agent.fit, _bi_sphere(agent.position))


def test_moead_cmaes_sample_follows_the_distribution():
    np.random.seed(0)
    opt = _runner().optimizer
    A = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, -0.5, 0.5]])
    C = A @ A.T
    vals, B = np.linalg.eigh(C)

    opt.mean = np.full((20000, 3), 0.5)
    opt.steps = np.full(20000, 0.01)
    opt.C_sqrt = np.broadcast_to((B * np.sqrt(vals)) @ B.T, (20000, 3, 3))
    X = opt._sample()

    np.testing.assert_allclose(X.mean(axis=0), 0.5, atol=1e-3)
    np.testing.assert_allclose(np.cov(X.T) / 0.01**2, C, atol=0.15)


@pytest.mark.parametrize("generations", [1, 2, 12])
def test_moead_cmaes_matches_reference_cma(generations):
    rng = np.random.default_rng(0)
    n, mu = 20, 10
    opt = _runner().optimizer
    opt.decomp_per_iter = 1
    opt.mean = rng.uniform(0.4, 0.6, (n, 3))
    opt.z = np.zeros(2)
    start = opt.mean.copy()

    ranked = [[] for _ in range(n)]
    for _ in range(generations):
        X = opt.mean + 0.2 * rng.standard_normal((n, 3))
        F = rng.uniform(0.1, 1.0, (n, 2))
        opt._update_distributions(X, F)
        for i, w in enumerate(np.maximum(opt.weight_vectors, 1e-6)):
            ranked[i].append(X[np.argsort(np.max(F / w, axis=1))])

    for i in range(n):
        mean, cov = _reference_cma(start[i], ranked[i], 0.3, mu, generations)
        np.testing.assert_allclose(opt.mean[i], mean)
        np.testing.assert_allclose(opt.steps[i] ** 2 * opt.C[i], cov, rtol=1e-6)


def test_moead_cmaes_replacement():
    runner = _runner(partitions=9, nr=2)
    space, opt = runner.space, runner.optimizer
    opt.z = np.zeros(2)
    for agent in space.agents:
        agent.fit = np.array([1.0, 1.0])
    child = space.agents[0].__class__(3, 1, 2, LB, UB)

    # Only solutions of the pool are replaced, up to `nr`
    child.fit = np.array([0.5, 0.5])
    opt._update_neighborhood(child, space, np.array([3, 4, 5, 6]))
    replaced = [i for i, a in enumerate(space.agents) if a.fit[0] == 0.5]
    assert len(replaced) == 2 and set(replaced) <= {3, 4, 5, 6}

    # Worse solutions are rejected
    child.fit = np.array([2.0, 2.0])
    opt._update_neighborhood(child, space, np.arange(10))
    assert all(a.fit.max() <= 1.0 for a in space.agents)


def test_moead_cmaes_evaluations_and_bounds():
    np.random.seed(0)
    positions = []

    def function(x):
        positions.append(x.ravel().copy())
        return _bi_sphere(x)

    runner = _runner(function)
    runner.start(MaxIterations(10))

    # One evaluation per subproblem in each generation
    assert runner.n_evals == len(positions) == 11 * 20
    assert np.all(positions >= LB) and np.all(positions <= UB)
    np.testing.assert_allclose(
        runner.optimizer.z, np.min([_bi_sphere(x) for x in positions], axis=0)
    )
    for agent in runner.space.agents:
        np.testing.assert_allclose(agent.fit, _bi_sphere(agent.position))


def test_moead_cmaes_convergence():
    np.random.seed(0)
    runner = _runner(partitions=49)
    runner.start(MaxIterations(100))

    t = np.linspace(0, 1, 2001)
    front = 0.75 * np.stack([t**2, (1 - t) ** 2], axis=1)
    fits = np.array([agent.fit for agent in runner.space.agents])
    hv = HV([1.0, 1.0])

    assert hv(fits) > 0.97 * hv(front)


def test_moead_cmaes_stays_finite_with_distant_offspring():
    rng = np.random.default_rng(0)
    opt = _runner().optimizer
    opt.mean = rng.uniform(size=(20, 3))
    opt.z = np.zeros(2)
    opt.steps[:] = 1e-12

    # Offspring much farther from the mean than the step size
    for _ in range(300):
        opt._update_distributions(
            rng.integers(0, 2, (20, 3)).astype(float), rng.uniform(size=(20, 2))
        )
        for value in (opt.mean, opt.C, opt.p_c, opt.p_sigma, opt.C_invsqrt):
            assert np.all(np.isfinite(value))
        assert np.all(opt.steps >= 1e-12) and np.all(opt.steps <= 1.0)
