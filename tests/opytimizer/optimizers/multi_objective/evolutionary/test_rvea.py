import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.core.agent import Agent
from opytimizer.optimizers.multi_objective.evolutionary import rvea
from opytimizer.spaces import HyperComplexSpace
from opytimizer.spaces.search import SearchSpace
from opytimizer.utils.operators import (
    ArithmeticCrossoverTensor,
    PolynomialMutationTensor,
    SBXCrossoverTensor,
)
from opytimizer.utils.reference_vectors import das_dennis

REFERENCE_VECTORS, N_AGENTS = das_dennis(2, 9)  # 10 agents/reference vectors


def test_rvea_compile():
    search_space = SearchSpace(
        n_agents=N_AGENTS,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    try:
        new_rvea = rvea.RVEA()
    except:
        new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
    finally:
        new_rvea.compile(search_space)


def test_rvea_crossover():
    search_space = SearchSpace(
        n_agents=N_AGENTS,
        n_variables=2,
        n_objectives=2,
        lower_bound=[1, 1],
        upper_bound=[10, 10],
    )

    new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
    child1, child2 = new_rvea.crossover_operator(
        search_space.agents[0], search_space.agents[1]
    )

    alpha = child1[0]
    assert type(alpha).__name__ == "Agent"


def test_rvea_mutation():
    search_space = SearchSpace(
        n_agents=N_AGENTS,
        n_variables=2,
        n_objectives=2,
        lower_bound=[1, 1],
        upper_bound=[10, 10],
    )

    new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)

    alpha = new_rvea.mutation_operator(search_space.agents[0])
    beta = new_rvea.mutation_operator(search_space.agents[1])

    assert type(alpha).__name__ == "Agent"
    assert type(beta).__name__ == "Agent"


def make_agent(fit):
    a = Agent(3, 1, 2, [0, 0, 0], [1, 1, 1])
    a.fit = np.array(fit)
    return a


def test_rvea_evaluate():
    def multi_square(x):
        f1 = np.sum(x**2)
        f2 = np.sum(x)
        return np.array([f1, f2])

    search_space = SearchSpace(
        n_agents=N_AGENTS,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
    new_rvea.compile(search_space)

    new_rvea.evaluate(search_space, multi_square)

    assert isinstance(search_space.pareto_front, list)
    search_space.update_pareto_front()
    assert len(search_space.pareto_front) > 0


def test_rvea_update():
    def multi_square(x):
        f1 = np.sum(x**2)
        f2 = np.sum(x)
        return np.array([f1, f2])

    search_space = SearchSpace(
        n_agents=N_AGENTS,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
    new_rvea.compile(search_space)
    new_rvea.evaluate(space=search_space, function=multi_square)
    new_rvea.update(search_space, multi_square)


def test_rvea_reference_vectors():
    search_space = SearchSpace(
        n_agents=9,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    try:
        new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
        new_rvea.compile(space=search_space)
    except:
        search_space = SearchSpace(
            n_agents=N_AGENTS,
            n_variables=2,
            n_objectives=2,
            lower_bound=[0, 0],
            upper_bound=[10, 10],
        )
    finally:
        assert search_space.n_agents == len(REFERENCE_VECTORS)


def _dtlz2(x):
    x = np.asarray(x).reshape(-1)
    g = np.sum((x[2:] - 0.5) ** 2)
    a, b = x[0] * np.pi / 2, x[1] * np.pi / 2
    return np.array(
        [
            (1 + g) * np.cos(a) * np.cos(b),
            (1 + g) * np.cos(a) * np.sin(b),
            (1 + g) * np.sin(a),
        ]
    )


def test_rvea_default_operators_follow_the_paper():
    space = SearchSpace(N_AGENTS, 6, 2, [0.0] * 6, [1.0] * 6)
    new_rvea = rvea.RVEA(reference_vectors=REFERENCE_VECTORS)
    new_rvea.compile(space)

    assert new_rvea.crossover_operator.eta == 30
    assert new_rvea.crossover_operator.rate == 1.0
    assert new_rvea.mutation_operator.eta == 20
    assert new_rvea.mutation_operator.rate == 1.0 / 6


def test_rvea_population_varies_as_in_the_paper():
    np.random.seed(0)
    weights, n = das_dennis(3, 6)
    space = SearchSpace(n, 8, 3, [0.0] * 8, [1.0] * 8)
    new_rvea = rvea.RVEA(reference_vectors=weights, max_generations=20)
    new_rvea.compile(space)
    new_rvea.evaluate(space, _dtlz2)

    sizes = []
    for _ in range(20):
        new_rvea.update(space, _dtlz2)
        sizes.append(len(space.agents))

        # One elitist per non-empty subpopulation, all of them distinct
        assert 1 <= len(space.agents) <= n
        assert len({id(a) for a in space.agents}) == len(space.agents)

    # Empty subpopulations do happen, so the population size really varies
    assert min(sizes) < n


def test_rvea_tensor_population_size_is_constant():
    np.random.seed(0)
    env = Environment("numpy", "float64")
    weights, n = das_dennis(3, 6)
    space = SearchSpace(n, 8, 3, [0.0] * 8, [1.0] * 8, env=env, tensorized=True)

    def batch(X, xp=np):
        return np.stack([_dtlz2(x) for x in X.reshape(X.shape[0], -1)])

    new_rvea = rvea.RVEATensor(reference_vectors=weights, max_generations=20)
    new_rvea.compile(space)
    new_rvea.evaluate(space, batch)

    for _ in range(20):
        new_rvea.update(space, batch)
        k = int(new_rvea._n_survivors)

        assert space.X.shape[0] == space.F.shape[0] == n
        # Rows beyond the K survivors repeat survivors
        survivors = {tuple(f) for f in space.F[:k]}
        assert all(tuple(f) in survivors for f in space.F[k:])


def _float32_space(n_agents, tensorized, backend="numpy"):
    env = Environment(backend, "float32")
    return SearchSpace(
        n_agents, 8, 3, [0.0] * 8, [1.0] * 8, env=env, tensorized=tensorized
    )


def _batch_dtlz2(X, xp=np):
    host = X.get() if hasattr(X, "get") else X
    F = np.stack([_dtlz2(x) for x in host.reshape(host.shape[0], -1)]).astype(
        np.float32
    )
    return xp.asarray(F)


def test_rvea_selection_runs_in_float64_with_float32_objectives():
    np.random.seed(0)
    weights, n = das_dennis(3, 6)
    space = _float32_space(n, tensorized=False)

    def f32(x):
        return np.asarray(_dtlz2(x), dtype=np.float32)

    new_rvea = rvea.RVEA(reference_vectors=weights, max_generations=5)
    new_rvea.compile(space)
    new_rvea.evaluate(space, f32)
    new_rvea.update(space, f32)

    # The APD selection must not run in float32 (ties would keep the parents)
    assert new_rvea.z.dtype == np.float64


def _check_tensor_keeps_dtype(optimizer_cls, backend):
    weights, n = das_dennis(3, 6)
    space = _float32_space(n, tensorized=True, backend=backend)
    new_rvea = optimizer_cls(reference_vectors=weights, max_generations=5)
    new_rvea.compile(space)
    new_rvea.evaluate(space, _batch_dtlz2)

    for _ in range(5):
        new_rvea.update(space, _batch_dtlz2)
        # The population stays in the dtype of the environment...
        assert space.X.dtype == np.float32
        assert space.F.dtype == np.float32
        # ...while the selection runs in float64
        assert new_rvea.z.dtype == np.float64


def test_rvea_tensor_keeps_float32_population():
    np.random.seed(0)
    _check_tensor_keeps_dtype(rvea.RVEATensor, "numpy")


def test_rvea_cuda_keeps_float32_population():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("No CUDA device available")

    cp.random.seed(0)
    _check_tensor_keeps_dtype(rvea.RVEACuda, "cupy")


@pytest.fixture(params=["RVEATensor-numpy", "RVEATensor-cupy", "RVEACuda-cupy"])
def variant(request):
    cls, backend = request.param.split("-")
    if backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("no CUDA device")
        except Exception:
            pytest.skip("no CUDA device")

    return getattr(rvea, cls), backend


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _tensor_space(backend, n_agents, n_dimensions=1, dtype="float64", seed=0):
    env = Environment(backend, dtype)
    np.random.seed(seed)
    env.xp.random.seed(seed)

    if n_dimensions == 1:
        space = SearchSpace(n_agents, 5, 3, [0] * 5, [1] * 5, env=env, tensorized=True)
    else:
        space = HyperComplexSpace(
            n_agents=n_agents,
            n_variables=5,
            n_dimensions=n_dimensions,
            n_objectives=3,
            env=env,
            tensorized=True,
        )
    space.X[...] = env.xp.asarray(np.random.random(space.X.shape))

    return space


def _vectors(n_vectors):
    return np.random.default_rng(0).dirichlet(np.ones(3), n_vectors)


def _objectives(x, xp=np):
    distance = xp.sum((x[:, 2:] - 0.5) ** 2, axis=(1, 2))
    a, b = x[:, 0, 0], x[:, 1, 0]

    return xp.stack(
        [a * b + distance, a * (1 - b) + distance, 1 - a + distance], axis=1
    )


def _expected_elitists(F, V, penalty):
    """Straightforward implementation of the APD selection (Algorithm 2)."""
    F = F.astype(np.float64)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    cosines = V @ V.T
    np.fill_diagonal(cosines, -1)
    gammas = np.arccos(cosines.max(axis=1))

    F = F - F[np.isfinite(F).all(axis=1)].min(axis=0)
    norms = np.linalg.norm(F, axis=1)
    groups = {}
    for i in np.nonzero(np.isfinite(norms))[0]:
        cosines = V @ (F[i] / max(norms[i], 1e-10))
        j = cosines.argmax()
        angle = np.arccos(min(cosines[j], 1.0))
        distance = (1 + penalty * angle / (gammas[j] + 1e-10)) * norms[i]
        groups.setdefault(j, []).append((distance, i))

    return [min(groups[j])[1] for j in sorted(groups)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_dimensions", [1, 4])
@pytest.mark.parametrize("n_agents", [41, 300])
def test_rvea_tensor_selection(variant, dtype, n_dimensions, n_agents):
    cls, backend = variant
    space = _tensor_space(backend, n_agents, n_dimensions, dtype)
    xp = space.env.xp
    vectors, n_offspring = _vectors(n_agents), 2 * (n_agents // 2)

    optimizer = cls(reference_vectors=vectors, max_generations=10)
    optimizer.compile(space)
    optimizer.currentGeneration = 6

    # Only the first rows of the population are survivors, the others repeat them
    n_survivors = n_agents // 3
    optimizer._n_survivors = xp.asarray(n_survivors, dtype=optimizer._n_survivors.dtype)
    rows = np.arange(n_agents) % n_survivors
    X = np.random.random((n_agents + n_offspring,) + space.X.shape[1:]).astype(dtype)
    F = np.random.random((n_agents + n_offspring, 3)).astype(dtype)
    X[:n_agents], F[:n_agents] = X[rows], F[rows]
    # Solutions that cannot be compared are discarded
    F[-3:] = np.inf

    space.X, space.F = xp.asarray(X[:n_agents]), xp.asarray(F[:n_agents])
    optimizer._select(space, xp.asarray(X[n_agents:]), xp.asarray(F[n_agents:]))

    expected = _expected_elitists(F, vectors.astype(dtype), 3 * 0.6**2)
    assert int(optimizer._n_survivors) == len(expected) < n_agents
    expected = np.resize(expected, n_agents)
    np.testing.assert_array_equal(_to_numpy(space.X), X[expected])
    np.testing.assert_array_equal(_to_numpy(space.F), F[expected])


def test_rvea_tensor_gammas(variant):
    cls, backend = variant
    space = _tensor_space(backend, 50)
    vectors = _vectors(50)

    optimizer = cls(reference_vectors=vectors)
    optimizer.compile(space)

    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    angles = np.arccos(np.clip(vectors @ vectors.T, -1, 1))
    np.fill_diagonal(angles, np.inf)
    np.testing.assert_allclose(
        _to_numpy(optimizer._gammas), angles.min(axis=1), rtol=1e-9
    )

    optimizer._update_gammas(optimizer._xp, max_elements=120)
    np.testing.assert_allclose(
        _to_numpy(optimizer._gammas), angles.min(axis=1), rtol=1e-9
    )


def test_rvea_tensor_distinguishes_close_vectors(variant):
    cls, backend = variant
    n_agents = 64
    space = _tensor_space(backend, n_agents)
    xp = space.env.xp

    # The angles between these vectors are smaller than the precision of float32
    angles = np.pi / 4 + 1e-9 * np.random.permutation(n_agents)
    vectors = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_agents)], axis=1)

    optimizer = cls(reference_vectors=vectors)
    optimizer.compile(space)
    optimizer.z = xp.zeros(3)
    F = 2 * vectors[np.random.permutation(n_agents)]
    found, _ = optimizer._compute_distances(
        xp.asarray(F), xp.ones(n_agents, dtype=bool), xp
    )

    cosines = F @ vectors.T / 2
    np.testing.assert_allclose(
        cosines[np.arange(n_agents), _to_numpy(found)], cosines.max(axis=1), atol=4e-16
    )


def test_rvea_tensor_blocks():
    space = _tensor_space("numpy", 50)
    optimizer = rvea.RVEATensor(reference_vectors=_vectors(50))
    optimizer.compile(space)
    optimizer.currentGeneration, optimizer.z = 100, np.zeros(3)

    F, valid = np.random.random((120, 3)), np.random.random(120) < 0.8
    expected = optimizer._compute_distances(F, valid, np)
    blocks = optimizer._compute_distances(F, valid, np, max_elements=350)

    np.testing.assert_array_equal(blocks[0], expected[0])
    np.testing.assert_allclose(blocks[1], expected[1], rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_agents", [12, 13])
def test_rvea_tensor_mating(variant, dtype, n_agents):
    cls, backend = variant
    space = _tensor_space(backend, n_agents, n_dimensions=4, dtype=dtype)
    env, n_pairs = space.env, n_agents // 2

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(env, rate=0.0),
        mutation_operator=PolynomialMutationTensor(env, rate=0.0),
        reference_vectors=_vectors(n_agents),
    )
    optimizer.compile(space)
    optimizer._n_survivors = env.xp.asarray(5, dtype=optimizer._n_survivors.dtype)

    X, parents = _to_numpy(space.X), []
    for optimizer.currentGeneration in range(40):
        offspring = _to_numpy(optimizer._create_offspring(space))
        assert offspring.shape == (2 * n_pairs,) + X.shape[1:]
        copied = (offspring[:, None] == X).all(axis=(2, 3))
        assert np.all(copied.sum(axis=1) == 1)
        parents.append(copied.argmax(axis=1).reshape(2, n_pairs))

    # Every survivor mates, the padding rows do not and the parents are different
    first, second = np.concatenate(parents, axis=1)
    assert set(first) == set(second) == set(range(5))
    assert np.all(first != second)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rvea_tensor_variation(variant, dtype):
    cls, backend = variant
    n_agents = 4000
    space = _tensor_space(backend, n_agents, dtype=dtype)
    xp = space.env.xp
    space.X[0], space.X[1] = 0.4, 0.6

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(space.env, eta=5),
        mutation_operator=PolynomialMutationTensor(space.env, eta=5, rate=0.2),
        reference_vectors=_vectors(n_agents),
    )
    optimizer.compile(space)
    optimizer._n_survivors = xp.asarray(2, dtype=optimizer._n_survivors.dtype)
    children = np.split(_to_numpy(optimizer._create_offspring(space)), 2)

    # Same distribution of the operators in float64, on the host
    host = Environment("numpy", "float64")
    bounds = np.zeros(5), np.ones(5)
    swap = np.random.random((40000, 1, 1)) < 0.5
    parent = np.where(swap, 0.4, 0.6) * np.ones((1, 5, 1))
    mutation = PolynomialMutationTensor(host, eta=5, rate=0.2)
    pair = SBXCrossoverTensor(host, eta=5)(parent, 1 - parent, *bounds)
    expected = [mutation(child, *bounds) for child in pair]

    for child, reference in zip(children, expected):
        assert child.dtype == dtype
        assert child.min() >= 0 and child.max() <= 1
        for threshold in (0.2, 0.35, 0.39, 0.41, 0.5, 0.59, 0.61, 0.8):
            assert np.mean(child <= threshold) == pytest.approx(
                np.mean(reference <= threshold), abs=0.025
            )
    # Both children of a pair are on opposite sides
    correlation = np.corrcoef(children[0].ravel(), children[1].ravel())[0, 1]
    reference = np.corrcoef(expected[0].ravel(), expected[1].ravel())[0, 1]
    assert correlation == pytest.approx(reference, abs=0.05)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_agents", [40, 41])
def test_rvea_tensor_optimization(variant, dtype, n_agents):
    cls, backend = variant

    fronts = []
    for _ in range(2):
        space = _tensor_space(backend, n_agents, dtype=dtype)
        optimizer = cls(reference_vectors=_vectors(n_agents), max_generations=100)
        function = Function(_objectives)
        runner = Opytimizer(
            space, optimizer, function, enable_logging=False, show_progress=False
        )
        runner.start(MaxIterations(100))

        assert function.n_calls == n_agents + 100 * 2 * (n_agents // 2)
        assert space.X.dtype == dtype and space.F.dtype == dtype
        np.testing.assert_allclose(
            _to_numpy(space.F),
            _to_numpy(_objectives(space.X, space.env.xp)),
            rtol=1e-5,
        )
        fronts.append(_to_numpy(space.F))

    # The sum of the objectives of a Pareto-optimal solution is 1
    assert fronts[0].sum(axis=1).mean() < 1.05
    np.testing.assert_array_equal(*fronts)


def test_rvea_tensor_custom_operators(variant):
    cls, backend = variant
    space = _tensor_space(backend, 40)
    initial = _to_numpy(_objectives(space.X, space.env.xp)).sum(axis=1).mean()

    optimizer = cls(
        crossover_operator=ArithmeticCrossoverTensor(space.env),
        reference_vectors=_vectors(40),
    )
    runner = Opytimizer(
        space,
        optimizer,
        Function(_objectives),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(50))

    assert _to_numpy(space.F).sum(axis=1).mean() < initial


def test_rvea_tensor_wrong_fitness_shape(variant):
    cls, backend = variant
    space = _tensor_space(backend, 40)
    optimizer = cls(reference_vectors=_vectors(40))
    optimizer.compile(space)

    with pytest.raises(e.SizeError):
        optimizer.evaluate(space, Function(lambda x: x.sum(axis=1)))


def test_rvea_cuda_requires_cupy():
    with pytest.raises(e.ValueError):
        rvea.RVEACuda(reference_vectors=_vectors(40)).compile(
            _tensor_space("numpy", 40)
        )
