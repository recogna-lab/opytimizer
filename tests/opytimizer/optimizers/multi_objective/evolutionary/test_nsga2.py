from unittest.mock import MagicMock

import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.optimizers.multi_objective.evolutionary import nsga2
from opytimizer.optimizers.multi_objective.evolutionary.nsga2 import NSGA2
from opytimizer.spaces import HyperComplexSpace, SearchSpace
from opytimizer.utils.operators import (
    ArithmeticCrossoverTensor,
    PolynomialMutationTensor,
    SBXCrossoverTensor,
)


class DummyAgent:
    def __init__(self, fit=None):
        self.fit = np.array([0.0, 0.0]) if fit is None else np.array(fit)
        self.position = np.array([0.0])


@pytest.fixture
def opt():
    return NSGA2(crossover_operator=MagicMock(), mutation_operator=MagicMock())


def test_rank_property(opt):
    opt.rank = [1, 2]
    assert np.array_equal(opt.rank, np.array([1, 2]))


def test_crowding_distance_property(opt):
    opt.crowding_distance = [1.5, 2.5]
    assert np.array_equal(opt.crowding_distance, np.array([1.5, 2.5]))


def test_compile(opt):
    space = MagicMock()
    space.n_agents = 5

    opt.compile(space)

    assert len(opt.crowding_distance) == 5
    assert np.all(opt.crowding_distance == 0.0)


def test_fast_non_dominated_sort(opt):
    agents = [DummyAgent([1.0, 1.0]), DummyAgent([2.0, 2.0]), DummyAgent([0.5, 3.0])]

    fronts, local_rank = opt._fast_non_dominated_sort(agents)

    assert len(fronts) > 0
    assert len(local_rank) == 3
    assert local_rank[0] == 0


def test_calculate_crowding_distance(opt):
    agents = [DummyAgent([1.0, 10.0]), DummyAgent([5.0, 5.0]), DummyAgent([10.0, 1.0])]

    distances = opt._calculate_crowding_distance([0, 1, 2], agents)

    assert distances[0] == np.inf
    assert distances[2] == np.inf
    assert distances[1] > 0


@pytest.fixture(params=["NSGA2Tensor-numpy", "NSGA2Tensor-cupy", "NSGA2Cuda-cupy"])
def variant(request):
    cls, backend = request.param.split("-")
    if backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("no CUDA device")
        except Exception:
            pytest.skip("no CUDA device")

    return getattr(nsga2, cls), backend


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _tensor_space(backend, n_agents, n_dimensions=1, n_objectives=3, dtype="float64"):
    env = Environment(backend, dtype)
    np.random.seed(0)
    env.xp.random.seed(0)

    if n_dimensions == 1:
        space = SearchSpace(
            n_agents, 5, n_objectives, [0] * 5, [1] * 5, env=env, tensorized=True
        )
    else:
        space = HyperComplexSpace(
            n_agents=n_agents,
            n_variables=5,
            n_dimensions=n_dimensions,
            n_objectives=n_objectives,
            env=env,
            tensorized=True,
        )
    space.X[...] = env.xp.asarray(np.random.random(space.X.shape))

    return space


def _objectives(x, xp=np):
    distance = xp.sum((x[:, 2:] - 0.5) ** 2, axis=(1, 2))
    a, b = x[:, 0, 0], x[:, 1, 0]

    return xp.stack(
        [a * b + distance, a * (1 - b) + distance, 1 - a + distance], axis=1
    )


def _expected_ranks(F):
    ranks, front = np.full(len(F), -1), 0
    while np.any(ranks < 0):
        active = np.flatnonzero(ranks < 0)
        dominated = [
            any(np.all(F[i] <= F[j]) and np.any(F[i] < F[j]) for i in active)
            for j in active
        ]
        ranks[active[~np.array(dominated)]] = front
        front += 1
    return ranks


def _expected_crowding(F, ranks):
    crowding = np.zeros(len(F), dtype=F.dtype)
    for front in np.unique(ranks):
        rows = np.flatnonzero(ranks == front)
        for f in F[rows].T:
            order = np.argsort(f, kind="stable")
            f, order = f[order], rows[order]
            if f[-1] > f[0]:
                crowding[order[1:-1]] += (f[2:] - f[:-2]) / (f[-1] - f[0])
            crowding[order[[0, -1]]] = np.inf
    return crowding


def _population(kind, n, n_objectives):
    F = np.random.default_rng(0).random((n, n_objectives))
    if kind == "front":
        F /= np.linalg.norm(F, axis=1, keepdims=True)
    elif kind == "lattice":
        F = np.floor(3 * F)
    elif kind == "chain":
        F = np.repeat(np.random.default_rng(0).permutation(n)[:, None], n_objectives, 1)
    return F


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["random", "front", "lattice", "chain"])
@pytest.mark.parametrize("n_agents, n_objectives", [(20, 2), (41, 3), (60, 10)])
@pytest.mark.parametrize("pairwise_limit", [1 << 12, 0])
def test_nsga2_tensor_selection(
    variant, monkeypatch, dtype, kind, n_agents, n_objectives, pairwise_limit
):
    cls, backend = variant
    monkeypatch.setattr(nsga2, "_PAIRWISE_LIMIT", pairwise_limit)
    n = n_agents + 2 * (n_agents // 2)
    F = _population(kind, n, n_objectives).astype(dtype)
    X = np.random.random((n, 5, 4)).astype(dtype)

    space = _tensor_space(backend, n_agents, 4, n_objectives, dtype)
    xp = space.env.xp
    optimizer = cls()
    optimizer.compile(space)

    ranks = _expected_ranks(F)
    crowding = _expected_crowding(F, ranks)
    rows = np.lexsort((-crowding, ranks))[:n_agents]
    n_fronts = ranks[rows].max() + 1

    # The number of fronts of the previous generation does not change the result
    for optimizer._n_rounds in (1, n_fronts, n_fronts + 3):
        space.X, space.F = xp.asarray(X[:n_agents]), xp.asarray(F[:n_agents])
        optimizer._select(space, xp.asarray(X[n_agents:]), xp.asarray(F[n_agents:]))

        np.testing.assert_array_equal(_to_numpy(space.F), F[rows])
        np.testing.assert_array_equal(_to_numpy(space.X), X[rows])
        np.testing.assert_array_equal(_to_numpy(optimizer.rank), ranks[rows])
        np.testing.assert_allclose(
            _to_numpy(optimizer.crowding_distance), crowding[rows], rtol=1e-5
        )
        if backend == "cupy":
            assert optimizer._n_rounds == n_fronts


def test_nsga2_tensor_infinite_objectives(variant):
    cls, backend = variant
    space = _tensor_space(backend, 20)
    xp = space.env.xp
    F = _population("random", 40, 3)
    F[::4] = np.inf
    F[1::4, 0] = np.inf

    optimizer = cls()
    optimizer.compile(space)
    space.F = xp.asarray(F[:20])
    optimizer._select(space, space.X.copy(), xp.asarray(F[20:]))

    # Every finite solution is better than the ones that are entirely infinite
    assert not np.any(np.all(np.isinf(_to_numpy(space.F)), axis=1))
    assert not np.any(np.isnan(_to_numpy(optimizer.crowding_distance)))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nsga2_tensor_tournament(variant, dtype):
    cls, backend = variant
    n_agents = 5000
    space = _tensor_space(backend, n_agents, 4, dtype=dtype)
    env = space.env

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(env, rate=0.0),
        mutation_operator=PolynomialMutationTensor(env, rate=0.0),
    )
    optimizer.compile(space)

    # The agents are identified by their positions
    space.X[...] = env.xp.arange(n_agents).reshape(-1, 1, 1) / n_agents
    ranks = np.arange(n_agents) % 2
    crowding = np.where(np.arange(n_agents) % 4 < 2, np.inf, 0.5)
    optimizer.rank = env.xp.asarray(ranks, dtype="int32")
    optimizer.crowding_distance = env.xp.asarray(crowding, dtype=dtype)
    if cls is nsga2.NSGA2Cuda:
        optimizer._set_mating()

    offspring = _to_numpy(optimizer._create_offspring(space))
    assert offspring.shape == (n_agents, 5, 4) and offspring.dtype == dtype
    assert np.all(offspring == offspring[:, :1, :1])
    parents = np.rint(offspring[:, 0, 0] * n_agents).astype(int)

    # Each group of agents has n / 4 of them, from the best to the worst
    group = 2 * ranks[parents] + (crowding[parents] == 0.5)
    np.testing.assert_allclose(
        np.bincount(group, minlength=4) / n_agents,
        [7 / 16, 5 / 16, 3 / 16, 1 / 16],
        atol=0.03,
    )
    # The parents of a pair and the winners of a tie are not related
    first, second = parents[: n_agents // 2], parents[n_agents // 2 :]
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.1
    assert parents.mean() == pytest.approx(n_agents / 2, rel=0.05)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_agents", [40, 41])
def test_nsga2_tensor_optimization(variant, dtype, n_agents):
    cls, backend = variant

    fronts = []
    for _ in range(2):
        space = _tensor_space(backend, n_agents, dtype=dtype)
        optimizer, function = cls(), Function(_objectives)
        runner = Opytimizer(
            space, optimizer, function, enable_logging=False, show_progress=False
        )
        runner.start(MaxIterations(100))

        assert function.n_calls == n_agents + 100 * 2 * (n_agents // 2)
        assert space.X.dtype == dtype and space.F.dtype == dtype
        assert optimizer.crowding_distance.dtype == dtype
        np.testing.assert_allclose(
            _to_numpy(space.F),
            _to_numpy(_objectives(space.X, space.env.xp)),
            rtol=1e-5,
        )
        fronts.append(_to_numpy(space.F))

    # The sum of the objectives of a Pareto-optimal solution is 1
    assert fronts[0].sum(axis=1).mean() < 1.1
    np.testing.assert_array_equal(*fronts)


def test_nsga2_tensor_custom_operators(variant):
    cls, backend = variant
    space = _tensor_space(backend, 40)
    initial = _to_numpy(_objectives(space.X, space.env.xp)).sum(axis=1).mean()

    optimizer = cls(crossover_operator=ArithmeticCrossoverTensor(space.env))
    runner = Opytimizer(
        space,
        optimizer,
        Function(_objectives),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(50))

    assert _to_numpy(space.F).sum(axis=1).mean() < initial


def test_nsga2_tensor_wrong_fitness_shape(variant):
    cls, backend = variant
    space = _tensor_space(backend, 40)
    optimizer = cls()
    optimizer.compile(space)

    with pytest.raises(e.SizeError):
        optimizer.evaluate(space, Function(lambda x: x.sum(axis=1)))


def test_nsga2_cuda_requires_cupy():
    with pytest.raises(e.ValueError):
        nsga2.NSGA2Cuda().compile(_tensor_space("numpy", 40))
