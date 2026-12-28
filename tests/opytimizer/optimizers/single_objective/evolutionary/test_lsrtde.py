import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxEvaluations, MaxIterations
from opytimizer.optimizers.single_objective.evolutionary import lsrtde
from opytimizer.spaces import HyperComplexSpace, SearchSpace
from opytimizer.utils import exception as e

VARIANTS = [(lsrtde.LSRTDE, False), (lsrtde.LSRTDETensor, True)]


def _sphere(x):
    return (x**2).sum(axis=(-2, -1)) if x.ndim == 3 else (x**2).sum()


def _runner(optimizer, tensorized, n_agents=20, pointer=_sphere, env=None, **kwargs):
    if env is None:
        env = Environment("numpy", "float64")
    space = SearchSpace(
        n_agents, 3, 1, [-5, -4, 1], [5, 6, 7], tensorized=tensorized, env=env
    )

    return Opytimizer(
        space,
        optimizer,
        Function(pointer, **kwargs),
        enable_logging=False,
        show_progress=False,
    )


def _population(space, tensorized):
    if tensorized:
        return space.X, space.F

    return (
        np.array([agent.position for agent in space.agents]),
        np.array([float(np.squeeze(agent.fit)) for agent in space.agents]),
    )


@pytest.mark.parametrize("optimizer, _", VARIANTS)
def test_lsrtde_params(optimizer, _):
    opt = optimizer()
    assert (opt.H, opt.k_p, opt.N_min) == (5, 3.0, 4)

    opt = optimizer(params={"MAX_NFE": 500, "H": 7, "k_p": 2.0, "N_min": 6})
    assert (opt.MAX_NFE, opt.H, opt.k_p, opt.N_min) == (500, 7, 2.0, 6)


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_compile(optimizer, tensorized):
    opt = _runner(optimizer(), tensorized).optimizer

    assert opt.SR == 0.5
    assert opt.k == opt.n_c == 0
    np.testing.assert_array_equal(opt.M_CR, np.ones(5))

    with pytest.raises(e.ValueError):
        _runner(optimizer(), tensorized, n_agents=3)

    with pytest.raises(e.ValueError):
        _runner(optimizer(N_min=3), tensorized)


@pytest.mark.parametrize("n_agents", [4, 5, 50])
@pytest.mark.parametrize("SR", [0.0, 0.1, 1.0])
def test_lsrtde_indexes_are_different(n_agents, SR):
    np.random.seed(0)
    n_best = max(2, int(0.7 * np.exp(-7 * SR) * n_agents))
    seen = set()

    for _ in range(200):
        fitness = np.random.uniform(size=n_agents)
        indexes = np.array(lsrtde._select_indexes(np, fitness, SR, 3.0))

        assert indexes.shape == (4, n_agents)
        assert indexes.min() >= 0 and indexes.max() < n_agents
        assert np.all(np.diff(np.sort(indexes, axis=0), axis=0) > 0)
        assert indexes[1].max() < n_best
        seen.update(indexes[1])

    assert seen == set(range(n_best))


def test_lsrtde_rank_based_selection():
    np.random.seed(0)
    n_agents = 100
    fitness = np.random.permutation(n_agents).astype(float)  # fitness == rank

    ranks, others = [], []
    for _ in range(2000):
        r1, _, r2, r3 = lsrtde._select_indexes(np, fitness, 0.0, 3.0)
        ranks.append(fitness[r2])
        others.append(np.stack([r1, r3]))

    weights = np.exp(-3.0 * np.arange(n_agents) / n_agents).reshape(10, 10).sum(axis=1)
    observed = np.histogram(ranks, bins=10, range=(0, n_agents))[0]
    np.testing.assert_allclose(
        observed / observed.sum(), weights / weights.sum(), atol=0.01
    )

    # r1 and r3 do not have any pressure
    observed = np.histogram(others, bins=10, range=(0, n_agents))[0]
    np.testing.assert_allclose(observed / observed.sum(), 0.1, atol=0.01)


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
@pytest.mark.parametrize("SR", [0.0, 0.2, 1.0])
def test_lsrtde_sample_parameters(optimizer, tensorized, SR):
    np.random.seed(0)
    opt = _runner(optimizer(), tensorized).optimizer
    opt.N_G = 20000
    opt.SR = np.float64(SR)
    opt.M_CR = np.full(5, 0.5)
    F, CR = opt._sample_parameters()

    assert F.shape == CR.shape == (20000,)
    assert np.isclose(F.mean(), 0.4 + 0.25 * np.tanh(5 * SR), atol=1e-3)
    assert np.isclose(F.std(), 0.02, atol=1e-3)
    assert np.isclose(CR.mean(), 0.5, atol=2e-3)
    assert np.isclose(CR.std(), 0.05, atol=2e-3)

    opt.M_CR = np.ones(5)
    assert opt._sample_parameters()[1].max() == 1.0


def test_lsrtde_mutate():
    v = lsrtde.LSRTDE()._mutate(
        0.5, np.full(2, 1.0), np.full(2, 3.0), np.full(2, 10.0), np.full(2, 4.0)
    )

    np.testing.assert_array_equal(v, 1.0 + 0.5 * (3.0 - 1.0) + 0.5 * (10.0 - 4.0))


def test_lsrtde_crossover():
    np.random.seed(0)
    opt = lsrtde.LSRTDE()
    v, x = np.ones((10, 1)), np.zeros((10, 1))

    # At least one component always comes from the donor vector
    u, CR_a = opt._crossover(0.0, v, x)
    assert u.sum() == 1 and CR_a == 0.1

    u, CR_a = opt._crossover(1.0, v, x)
    assert u.sum() == 10 and CR_a == 1.0

    u, CR_a = opt._crossover(0.5, v, x)
    assert np.isclose(CR_a, u.mean())


def test_lsrtde_repair():
    np.random.seed(0)
    lb, ub = np.array([[-1.0], [0.0], [2.0]]), np.array([[1.0], [1.0], [3.0]])
    u = lsrtde.LSRTDE()._repair(np.array([[-9.0], [0.3], [9.0]]), lb, ub)

    assert np.all((u >= lb) & (u <= ub))
    assert u[1] == 0.3
    assert u[0] != lb[0] and u[2] != ub[2]


def test_lsrtde_trial_vectors_tensor():
    np.random.seed(0)
    runner = _runner(lsrtde.LSRTDETensor(), True)
    runner.start(MaxIterations(1))
    opt, X = runner.optimizer, runner.space.X
    n_agents = len(X)
    opt._lb, opt._ub = np.full((1, 3, 1), -1e3), np.full((1, 3, 1), 1e3)

    F = np.linspace(0.1, 0.9, n_agents)
    indexes = lsrtde._select_indexes(np, runner.space.F, 0.2, 3.0)
    r1, pbest, r2, r3 = indexes

    U, CR_a = opt._trial_vectors(X, F, np.ones(n_agents), indexes)
    reference = lsrtde.LSRTDE()
    for i in range(n_agents):
        v = reference._mutate(
            F[i], X[r1[i]], opt.X_top[pbest[i]], X[r2[i]], opt.X_top[r3[i]]
        )
        np.testing.assert_allclose(U[i], v)
    np.testing.assert_array_equal(CR_a, 1.0)

    # Without crossover, only one component differs from x_r1
    U, CR_a = opt._trial_vectors(X, F, np.full(n_agents, -1.0), indexes)
    assert np.all((U != X[r1]).sum(axis=(1, 2)) <= 1)
    np.testing.assert_allclose(CR_a, 1 / 3)


def test_lsrtde_update_memory():
    CR, delta = np.array([0.2, 0.8, 0.5]), np.array([1.0, 3.0, 0.0])
    lehmer = (1 * 0.2**2 + 3 * 0.8**2) / (1 * 0.2 + 3 * 0.8)

    default = _runner(lsrtde.LSRTDE(), False).optimizer
    tensor = _runner(lsrtde.LSRTDETensor(), True).optimizer
    updates = [
        lambda ok: default._update_memory(CR[ok], delta[ok]),
        lambda ok: tensor._update_memory(ok, CR, delta),
    ]

    for opt, update in zip((default, tensor), updates):
        update(np.array([True, True, False]))
        np.testing.assert_allclose(opt.M_CR, [0.5 * (1 + lehmer), 1, 1, 1, 1])
        assert opt.k == 1

        # Nothing changes without successful trials
        update(np.zeros(3, bool))
        assert opt.k == 1

        # Only ties: there are no weights
        opt.M_CR[1] = 0.4
        update(np.array([False, False, True]))
        np.testing.assert_allclose(opt.M_CR[1], 0.7)
        assert opt.k == 2

        # The index returns to the first cell
        opt.k = opt.k * 0 + 4
        update(np.array([True, False, False]))
        assert opt.k == 0


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_replaces_consecutive_agents(optimizer, tensorized):
    """Trials that are always better replace the agents in order, starting at `n_c`."""

    class Decreasing:
        value = 1000.0

        def __call__(self, x):
            n = x.shape[0] if x.ndim == 3 else 1
            out = self.value - np.arange(1, n + 1)
            self.value -= n
            return out if x.ndim == 3 else out[0]

    np.random.seed(0)
    opt = optimizer(MAX_NFE=10**9)
    runner = _runner(opt, tensorized, n_agents=6, pointer=Decreasing())
    runner.start(MaxIterations(1))

    _, fitness = _population(runner.space, tensorized)
    np.testing.assert_array_equal(fitness, 994.0 - np.arange(1, 7))
    np.testing.assert_array_equal(opt.F_top, np.sort(fitness))
    assert opt.SR == 1.0
    assert opt.n_c == 0


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_failed_trials_change_nothing(optimizer, tensorized):
    class Increasing:
        value = 0.0

        def __call__(self, x):
            n = x.shape[0] if x.ndim == 3 else 1
            out = self.value + np.arange(1, n + 1)
            self.value += n
            return out if x.ndim == 3 else out[0]

    np.random.seed(0)
    opt = optimizer(MAX_NFE=10**9)
    runner = _runner(opt, tensorized, n_agents=6, pointer=Increasing())
    runner.start(MaxIterations(3))

    _, fitness = _population(runner.space, tensorized)
    np.testing.assert_array_equal(fitness, np.arange(1, 7))
    np.testing.assert_array_equal(opt.F_top, np.arange(1, 7))
    np.testing.assert_array_equal(opt.M_CR, np.ones(5))
    assert opt.SR == 0.0
    assert opt.k == opt.n_c == 0


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_top_population_holds_the_best_solutions(optimizer, tensorized):
    evaluated = []

    def record(x):
        out = _sphere(x)
        evaluated.extend(np.atleast_1d(out).tolist())
        return out

    np.random.seed(0)
    opt = optimizer(MAX_NFE=400)
    runner = _runner(opt, tensorized, pointer=record)
    runner.start(MaxIterations(8))

    _, fitness = _population(runner.space, tensorized)
    assert np.all(np.diff(opt.F_top) >= 0)
    assert np.all(opt.F_top <= np.sort(fitness))
    assert np.isclose(opt.F_top[0], min(evaluated))
    np.testing.assert_allclose(_sphere(opt.X_top), opt.F_top)
    assert np.isclose(float(np.squeeze(runner.space.best_agent.fit)), min(evaluated))


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_population_size_reduction(optimizer, tensorized):
    np.random.seed(0)
    opt = optimizer(MAX_NFE=600)
    runner = _runner(opt, tensorized, n_agents=40)

    n_evals, size = 40, 40
    runner.start(MaxIterations(1))
    for _ in range(60):
        n_evals += size
        size = max(4, int(np.round((4 - 40) / 600 * n_evals + 40)))

        X, fitness = _population(runner.space, tensorized)
        assert runner.n_evals == n_evals
        assert len(X) == len(runner.space.agents) == runner.space.n_agents == size
        assert len(opt.X_top) == opt.N_G == size
        assert 0 <= opt.n_c < size

        np.testing.assert_allclose(_sphere(X), fitness)
        lb, ub = runner.space.lb.reshape(-1, 1), runner.space.ub.reshape(-1, 1)
        assert np.all((X >= lb) & (X <= ub))

        opt.update(runner.space, runner.function)

    assert size == 4


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_converges(optimizer, tensorized):
    np.random.seed(0)
    runner = _runner(optimizer(MAX_NFE=6000), tensorized, n_agents=60)
    runner.start(MaxEvaluations(6000))

    # The optimum, [0, 0, 1], is on the bound of the third variable
    best = runner.space.best_agent
    assert np.isclose(float(np.squeeze(best.fit)), 1.0, atol=1e-2)
    assert np.isclose(np.sum(np.asarray(best.position) ** 2), np.squeeze(best.fit))


def test_lsrtde_budget_exhausted_inside_update():
    np.random.seed(0)
    runner = _runner(lsrtde.LSRTDE(), False, budget=35)
    runner.start(MaxIterations(10))

    assert runner.n_evals == 35
    X, fitness = _population(runner.space, False)
    np.testing.assert_allclose(_sphere(X), fitness)
    assert runner.space.best_agent.fit <= fitness.min()


@pytest.mark.parametrize("optimizer, tensorized", VARIANTS)
def test_lsrtde_can_be_reused_and_saved(optimizer, tensorized, tmp_path):
    np.random.seed(0)
    opt = optimizer(MAX_NFE=200)
    _runner(opt, tensorized).start(MaxIterations(5))

    runner = _runner(opt, tensorized, n_agents=10)
    runner.start(MaxIterations(1))
    assert runner.n_evals == 20
    assert len(opt.X_top) == opt.N_G <= 10

    runner.save(str(tmp_path / "runner.pkl"))
    loaded = Opytimizer.load(str(tmp_path / "runner.pkl"))
    loaded.start(MaxIterations(2))
    np.testing.assert_allclose(_sphere(loaded.optimizer.X_top), loaded.optimizer.F_top)


def test_lsrtde_hyper_complex_space():
    np.random.seed(0)
    space = HyperComplexSpace(12, 3, 4, 1)
    runner = Opytimizer(
        space,
        lsrtde.LSRTDE(MAX_NFE=200),
        Function(_sphere),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(3))

    X, fitness = _population(space, False)
    assert X.shape[1:] == (3, 4)
    np.testing.assert_allclose(_sphere(X), fitness, rtol=1e-5)


def test_lsrtde_gpu():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CUDA device not available")

    cp.random.seed(0)
    opt = lsrtde.LSRTDETensor(MAX_NFE=4000)
    runner = _runner(opt, True, n_agents=60, env=Environment("cupy", "float32"))
    runner.start(MaxEvaluations(4000))

    assert isinstance(opt.X_top, cp.ndarray)
    assert opt.X_top.dtype == runner.space.X.dtype == cp.float32
    assert len(runner.space.X) == opt.N_G == 4
    assert np.isclose(float(np.squeeze(runner.space.best_agent.fit)), 1.0, atol=5e-2)
