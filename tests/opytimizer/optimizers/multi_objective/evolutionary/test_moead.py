import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxEvaluations
from opytimizer.math.aggregation import (
    PBI,
    ModifiedTchebycheff,
    Tchebycheff,
    WeightedSum,
)
from opytimizer.optimizers.multi_objective.evolutionary import moead
from opytimizer.spaces import HyperComplexSpace
from opytimizer.spaces.search import SearchSpace
from opytimizer.utils.operators import (
    ArithmeticCrossoverTensor,
    PolynomialMutationTensor,
    SBXCrossoverTensor,
)
from opytimizer.utils.reference_vectors import das_dennis


def test_moead_params():
    params = {"neighborhood_size": 10}

    new_moead = moead.MOEAD(params=params)

    assert new_moead.neighborhood_size == 10


def test_moead_params_setter():
    new_moead = moead.MOEAD()

    try:
        new_moead.neighborhood_size = "d"
    except:
        new_moead.neighborhood_size = 10

    try:
        new_moead.neighborhood_size = 1
    except:
        new_moead.neighborhood_size = 10

    assert new_moead.neighborhood_size == 10


def test_moead_compile():
    weights, n_agents = das_dennis(2, 19)
    search_space = SearchSpace(
        n_agents=n_agents,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_moead = moead.MOEAD(weight_vectors=weights)
    new_moead.compile(search_space)

    assert isinstance(new_moead.T, np.ndarray)
    assert isinstance(new_moead.z, np.ndarray)
    assert new_moead.z.shape[0] == 2


def test_moead_genetic_operators():
    weights, n_agents = das_dennis(2, 19)
    search_space = SearchSpace(
        n_agents=n_agents,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_moead = moead.MOEAD(weight_vectors=weights)
    new_moead.compile(search_space)

    parent1 = search_space.agents[0]
    parent2 = search_space.agents[1]

    children = new_moead._genetic_operators(parent1, parent2)

    assert len(children) > 0
    child1 = children[0]
    assert child1.position.shape == parent1.position.shape
    if len(children) == 2:
        child2 = children[1]
        assert child2.position.shape == parent2.position.shape


def test_moead_evaluate():
    def multi_square(x):
        f1 = np.sum(x**2)
        f2 = np.sum(x)
        return np.array([f1, f2])

    weights, n_agents = das_dennis(2, 19)
    search_space = SearchSpace(
        n_agents=n_agents,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_moead = moead.MOEAD(weight_vectors=weights)
    new_moead.compile(search_space)

    new_moead.evaluate(search_space, multi_square)

    assert isinstance(new_moead.z, np.ndarray)
    assert new_moead.z.shape[0] == 2


def test_moead_update():
    def multi_square(x):
        f1 = np.sum(x**2)
        f2 = np.sum(x)
        return np.array([f1, f2])

    weights, n_agents = das_dennis(2, 19)
    search_space = SearchSpace(
        n_agents=n_agents,
        n_variables=2,
        n_objectives=2,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_moead = moead.MOEAD(weight_vectors=weights)
    new_moead.compile(search_space)

    new_moead.update(search_space, multi_square)


@pytest.fixture(params=["MOEADTensor-numpy", "MOEADTensor-cupy", "MOEADCuda-cupy"])
def variant(request):
    cls, backend = request.param.split("-")
    if backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                pytest.skip("no CUDA device")
        except Exception:
            pytest.skip("no CUDA device")

    return getattr(moead, cls), backend


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _tensor_space(backend, n_agents=40, n_dimensions=1, dtype="float64", seed=0):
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


def _weights(n_agents=40):
    return np.random.default_rng(0).dirichlet(np.ones(3), n_agents)


def _objectives(x, xp=np):
    distance = xp.sum((x[:, 2:] - 0.5) ** 2, axis=(1, 2))
    a, b = x[:, 0, 0], x[:, 1, 0]

    return xp.stack(
        [a * b + distance, a * (1 - b) + distance, 1 - a + distance], axis=1
    )


def _runner(optimizer, space, function=_objectives):
    return Opytimizer(
        space,
        optimizer,
        Function(function),
        enable_logging=False,
        show_progress=False,
    )


@pytest.mark.parametrize(
    "method", [WeightedSum(), Tchebycheff(), ModifiedTchebycheff(), PBI(theta=3.0)]
)
@pytest.mark.parametrize("n_dimensions", [1, 4])
def test_moead_tensor_replacement(variant, method, n_dimensions):
    cls, backend = variant
    space = _tensor_space(backend, n_dimensions=n_dimensions)
    xp = space.env.xp

    optimizer = cls(
        weight_vectors=_weights(), neighborhood_size=7, decomposition_method=method
    )
    optimizer.compile(space)

    F, F_new = np.random.random((2, 40, 3))
    X, X_new = _to_numpy(space.X).copy(), np.random.random(space.X.shape)
    z = np.minimum(F, F_new).min(axis=0)
    space.F, optimizer.z = xp.array(F), xp.array(z)

    T, W = _to_numpy(optimizer.T), _to_numpy(optimizer.weight_vectors)
    expected_X, expected_F = X.copy(), F.copy()
    for j in range(40):
        challengers = np.nonzero((T == j).any(axis=1))[0]
        values = method(F_new[challengers], W[[j] * len(challengers)], np, z=z)
        if len(challengers) and values.min() <= method(F[j], W[j], np, z=z):
            expected_X[j] = X_new[challengers[values.argmin()]]
            expected_F[j] = F_new[challengers[values.argmin()]]

    optimizer._replace(space, xp.asarray(X_new), xp.asarray(F_new))

    np.testing.assert_array_equal(_to_numpy(space.X), expected_X)
    np.testing.assert_array_equal(_to_numpy(space.F), expected_F)
    assert np.any(expected_F != F) and np.any(np.all(expected_F == F, axis=1))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_dimensions", [1, 4])
def test_moead_tensor_mating(variant, dtype, n_dimensions):
    cls, backend = variant
    space = _tensor_space(backend, n_dimensions=n_dimensions, dtype=dtype)
    env = space.env

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(env, rate=0.0),
        mutation_operator=PolynomialMutationTensor(env, rate=0.0),
        weight_vectors=_weights(),
        neighborhood_size=3,
    )
    optimizer.compile(space)
    offspring = [
        _to_numpy(optimizer._create_offspring(space)).copy() for _ in range(60)
    ]

    # Without variation, each offspring is a copy of one of the neighbors
    X, T = _to_numpy(space.X), _to_numpy(optimizer.T)
    for i in range(40):
        copied = {j for O in offspring for j in range(40) if np.array_equal(O[i], X[j])}
        assert copied == set(T[i])
        assert all(np.any(np.all(O[i] == X[T[i]], axis=(1, 2))) for O in offspring)


def test_moead_tensor_parents_are_different(variant):
    cls, backend = variant
    space = _tensor_space(backend)

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(space.env, gene_rate=1.0),
        mutation_operator=PolynomialMutationTensor(space.env, rate=0.0),
        weight_vectors=_weights(),
        neighborhood_size=2,
    )
    optimizer.compile(space)
    offspring = _to_numpy(optimizer._create_offspring(space))

    # Recombining two different parents changes every gene
    X, T = _to_numpy(space.X), _to_numpy(optimizer.T)
    assert not np.any(offspring[:, None] == X[T])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_moead_tensor_variation(variant, dtype):
    cls, backend = variant
    n_agents = 4000
    space = _tensor_space(backend, n_agents, dtype=dtype)
    xp = space.env.xp
    space.X[: n_agents // 2], space.X[n_agents // 2 :] = 0.4, 0.6

    optimizer = cls(
        crossover_operator=SBXCrossoverTensor(space.env, eta=5),
        mutation_operator=PolynomialMutationTensor(space.env, eta=5, rate=0.2),
        weight_vectors=_weights(n_agents),
        neighborhood_size=2,
    )
    half = n_agents // 2
    pairs = np.stack([np.arange(n_agents), (np.arange(n_agents) + half) % n_agents], 1)
    optimizer._build_neighborhood = lambda _: setattr(optimizer, "T", xp.asarray(pairs))
    optimizer.compile(space)
    offspring = _to_numpy(optimizer._create_offspring(space))

    # Same distribution of the operators in float64, on the host
    host = Environment("numpy", "float64")
    bounds = np.zeros(5), np.ones(5)
    swap = np.random.random(200000) < 0.5
    parent = np.where(swap, 0.4, 0.6).reshape(-1, 5, 1)
    expected = PolynomialMutationTensor(host, eta=5, rate=0.2)(
        SBXCrossoverTensor(host, eta=5)(parent, 1 - parent, *bounds)[0], *bounds
    )

    assert offspring.dtype == dtype
    assert offspring.min() >= 0 and offspring.max() <= 1
    for threshold in (0.2, 0.35, 0.39, 0.41, 0.5, 0.59, 0.61, 0.8):
        assert np.mean(offspring <= threshold) == pytest.approx(
            np.mean(expected <= threshold), abs=0.02
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("method", [PBI(), Tchebycheff()])
def test_moead_tensor_optimization(variant, dtype, method):
    cls, backend = variant

    fronts = []
    for _ in range(2):
        space = _tensor_space(backend, dtype=dtype)
        optimizer = cls(
            weight_vectors=_weights(), neighborhood_size=8, decomposition_method=method
        )
        optimizer.mutation_operator.rate = 0.2
        runner = _runner(optimizer, space)
        initial = _to_numpy(_objectives(space.X, space.env.xp)).sum(axis=1).mean()
        runner.start(MaxEvaluations(40 * 101))

        assert runner.function.n_calls == 40 * 101
        assert space.X.dtype == dtype and space.F.dtype == dtype
        np.testing.assert_allclose(
            _to_numpy(space.F),
            _to_numpy(_objectives(space.X, space.env.xp)),
            rtol=1e-5,
        )
        fronts.append(_to_numpy(space.F))

    # The sum of the objectives of a Pareto-optimal solution is 1
    assert fronts[0].sum(axis=1).mean() < min(1.05, initial)
    np.testing.assert_array_equal(*fronts)


class _CustomAggregation(Tchebycheff):
    pass


def test_moead_tensor_custom_components(variant):
    cls, backend = variant
    space = _tensor_space(backend)

    optimizer = cls(
        crossover_operator=ArithmeticCrossoverTensor(space.env),
        weight_vectors=_weights(),
        neighborhood_size=8,
        decomposition_method=_CustomAggregation(),
    )
    runner = _runner(optimizer, space)
    initial = _to_numpy(_objectives(space.X, space.env.xp)).sum(axis=1).mean()
    runner.start(MaxEvaluations(40 * 51))

    assert _to_numpy(space.F).sum(axis=1).mean() < initial


def test_moead_tensor_keeps_shared_operator(variant):
    cls, backend = variant
    space = _tensor_space(backend)
    crossover = SBXCrossoverTensor(space.env)

    optimizer = cls(
        crossover_operator=crossover, weight_vectors=_weights(), neighborhood_size=8
    )
    optimizer.compile(space)

    assert crossover.n_offspring == 2
    assert optimizer.crossover_operator.n_offspring == 1


def test_moead_tensor_neighborhood_blocks(variant):
    cls, backend = variant
    space = _tensor_space(backend)

    optimizer = cls(weight_vectors=_weights(), neighborhood_size=8)
    optimizer.compile(space)
    T = _to_numpy(optimizer.T)

    optimizer._build_neighborhood(optimizer._xp, max_elements=300)
    np.testing.assert_array_equal(_to_numpy(optimizer.T), T)
    np.testing.assert_array_equal(T[:, 0], np.arange(40))


def test_moead_tensor_wrong_fitness_shape(variant):
    cls, backend = variant
    space = _tensor_space(backend)
    optimizer = cls(weight_vectors=_weights(), neighborhood_size=8)
    optimizer.compile(space)

    with pytest.raises(e.SizeError):
        optimizer.evaluate(space, Function(lambda x, xp=np: xp.sum(x, axis=1)))


def test_moead_cuda_requires_cupy():
    with pytest.raises(e.ValueError):
        moead.MOEADCuda(weight_vectors=_weights()).compile(_tensor_space("numpy"))
