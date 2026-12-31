import numpy as np
import pytest

import opytimizer.utils.exception as e
from opytimizer.core import Environment
from opytimizer.core.agent import Agent
from opytimizer.spaces import HyperComplexSpace
from opytimizer.utils.operators import (
    ArithmeticCrossover,
    ArithmeticCrossoverTensor,
    BitFlipMutation,
    CudaVariation,
    GaussianMutation,
    OnePointCrossover,
    PolynomialMutation,
    PolynomialMutationTensor,
    SBXCrossover,
    SBXCrossoverTensor,
)


class MockAgent:
    def __init__(self, n_vars, lb=0.0, ub=1.0):
        self.position = np.random.uniform(lb, ub, (n_vars, 1))
        self.lb = np.full((n_vars, 1), lb)
        self.ub = np.full((n_vars, 1), ub)


def test_base_crossover_properties():
    crossover = ArithmeticCrossover()

    assert crossover.rate == 1.0
    assert crossover.n_offspring == 2

    crossover.rate = 0.5
    assert crossover.rate == 0.5

    crossover.n_offspring = 1
    assert crossover.n_offspring == 1

    with pytest.raises(e.ValueError):
        crossover.rate = 1.5

    with pytest.raises(e.ValueError):
        crossover.rate = -0.1


def test_arithmetic_crossover():
    parent1 = MockAgent(5)
    parent2 = MockAgent(5)

    crossover = ArithmeticCrossover(rate=1.0, gene_rate=1.0)
    children = crossover(parent1, parent2)

    assert len(children) == 2
    assert isinstance(children[0][0], Agent) or isinstance(children[0][0], MockAgent)
    assert children[0][0].position.shape == (5, 1)
    assert np.all(children[0][0].position >= parent1.lb)
    assert np.all(children[0][0].position <= parent1.ub)


def test_sbx_crossover():
    parent1 = MockAgent(10, 0, 10)
    parent2 = MockAgent(10, 0, 10)

    crossover = SBXCrossover(rate=1.0, eta=20, n_offspring=1)
    children = crossover(parent1, parent2)

    assert len(children) == 1
    assert children[0].position.shape == (10, 1)

    assert np.all(children[0].position >= parent1.lb)
    assert np.all(children[0].position <= parent1.ub)

    new_crossover = SBXCrossover(n_offspring=2)
    new_children = new_crossover(parent1, parent2)

    assert len(new_children) == 2
    assert new_children[0][0].position.shape == (10, 1)
    assert np.all(new_children[1][0].position >= parent2.lb)
    assert np.all(new_children[1][0].position <= parent2.ub)


def test_sbx_crossover_n_offspring():
    parent1 = MockAgent(5)
    parent2 = MockAgent(5)

    crossover = SBXCrossover(n_offspring=1)
    children = crossover(parent1, parent2)
    assert len(children) == 1

    crossover.n_offspring = 2
    children = crossover(parent1, parent2)
    assert len(children) == 2


def test_one_point_crossover():
    parent1 = MockAgent(10)
    parent2 = MockAgent(10)

    crossover = OnePointCrossover(rate=1.0, n_offspring=1)
    children = crossover(parent1, parent2)

    assert len(children) == 1
    assert children[0].position.shape == (10, 1)
    p1 = parent1.position.flatten()
    c1 = children[0].position.flatten()
    assert np.any(c1 == p1)

    new_crossover = OnePointCrossover(rate=1.0, n_offspring=2)
    new_children = new_crossover(parent1, parent2)

    assert len(new_children) == 2
    assert new_children[0][0].position.shape == (10, 1)
    assert new_children[1][0].position.shape == (10, 1)
    p1 = parent1.position.flatten()
    c1 = new_children[0][0].position.flatten()
    c2 = new_children[1][0].position.flatten()
    assert np.any(c1 == p1)
    assert np.any(c2 == p1)


def test_base_mutation_properties():
    mutation = GaussianMutation()

    assert mutation.rate == 0.025  # Default inherited

    mutation.rate = 0.5
    assert mutation.rate == 0.5

    with pytest.raises(e.ValueError):
        mutation.rate = 1.1


def test_gaussian_mutation():
    agent = MockAgent(10, 0, 10)
    mutation = GaussianMutation(std=1.0)
    mutation.rate = 1.0

    mutant = mutation(agent)

    assert mutant.position.shape == (10, 1)
    assert np.all(mutant.position >= agent.lb)
    assert np.all(mutant.position <= agent.ub)
    assert not np.array_equal(mutant.position, agent.position)


def test_bit_flip_mutation():
    agent = MockAgent(10, 0, 1)
    agent.position = np.round(agent.position)

    mutation = BitFlipMutation(rate=1.0)
    mutant = mutation(agent)

    assert mutant.position.shape == (10, 1)
    assert np.all(np.logical_or(mutant.position == 0, mutant.position == 1))

    diff = np.abs(mutant.position - agent.position)
    assert np.sum(diff) > 0


def test_polynomial_mutation():
    agent = MockAgent(10, 0, 10)
    mutation = PolynomialMutation(rate=1.0, eta=20)

    mutant = mutation(agent)

    assert mutant.position.shape == (10, 1)
    assert np.all(mutant.position >= agent.lb)
    assert np.all(mutant.position <= agent.ub)

    with pytest.raises(e.TypeError):
        mutation.eta = 20.5

    with pytest.raises(e.ValueError):
        mutation.eta = -1


def _cupy_or_skip():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")

    return cp


def _tensor_parents(shape, seed=0):
    rng = np.random.default_rng(seed)
    lb, ub = np.array([-1.0, 0.0, 2.0]), np.array([1.0, 5.0, 2.0])
    scale = (ub - lb)[:, None]
    X1, X2 = (lb[:, None] + rng.random(shape) * scale for _ in range(2))
    X2[::4] = X1[::4]

    return X1, X2, lb, ub


def _share_random_numbers(monkeypatch, cp):
    """`cupy.random.random` draws the same numbers as `numpy.random.random`."""

    monkeypatch.setattr(
        cp.random,
        "random",
        lambda size=None, dtype=float: cp.asarray(np.random.random(size), dtype),
    )


@pytest.mark.parametrize("n_dimensions", [1, 4])
@pytest.mark.parametrize("n_offspring", [1, 2])
@pytest.mark.parametrize("rate", [1.0, 0.5])
def test_sbx_crossover_tensor_fused(monkeypatch, n_dimensions, n_offspring, rate):
    cp = _cupy_or_skip()
    _share_random_numbers(monkeypatch, cp)
    X1, X2, lb, ub = _tensor_parents((40, 3, n_dimensions))

    children = []
    for backend, xp in (("numpy", np), ("cupy", cp)):
        np.random.seed(0)
        crossover = SBXCrossoverTensor(
            Environment(backend, "float64"), rate=rate, n_offspring=n_offspring
        )
        output = crossover(*(xp.asarray(x) for x in (X1, X2, lb, ub)))
        output = output if n_offspring == 2 else (output,)
        assert len(output) == n_offspring
        children.append([cp.asnumpy(c) for c in output])

    np.testing.assert_allclose(children[0], children[1], rtol=1e-12)
    assert np.any(children[0][0] != X1)


@pytest.mark.parametrize("n_dimensions", [1, 4])
def test_polynomial_mutation_tensor_fused(monkeypatch, n_dimensions):
    cp = _cupy_or_skip()
    _share_random_numbers(monkeypatch, cp)
    X, _, lb, ub = _tensor_parents((40, 3, n_dimensions))

    mutants = []
    for backend, xp in (("numpy", np), ("cupy", cp)):
        np.random.seed(0)
        mutation = PolynomialMutationTensor(Environment(backend, "float64"), rate=0.5)
        mutants.append(cp.asnumpy(mutation(*(xp.asarray(x) for x in (X, lb, ub)))))

    np.testing.assert_allclose(mutants[0], mutants[1], rtol=1e-12)
    assert np.any(mutants[0] != X)


def test_fused_operators_keep_dtype():
    cp = _cupy_or_skip()
    env = Environment("cupy", "float32")
    X1, X2, lb, ub = (cp.asarray(x) for x in _tensor_parents((40, 3, 1)))
    X1, X2 = X1.astype("float32"), X2.astype("float32")

    for child in SBXCrossoverTensor(env)(X1, X2, lb, ub):
        assert child.dtype == np.float32

    assert PolynomialMutationTensor(env)(X1, lb, ub).dtype == np.float32


def test_sbx_crossover_tensor_single_child():
    env = Environment("numpy", "float64")
    X1, X2 = np.full((20000, 1, 1), 0.4), np.full((20000, 1, 1), 0.6)
    lb, ub = np.zeros(1), np.ones(1)

    np.random.seed(0)
    child = SBXCrossoverTensor(env, n_offspring=1)(X1, X2, lb, ub)
    pair, _ = SBXCrossoverTensor(env)(X1, X2, lb, ub)

    # The single child follows the distribution of the first child of a pair
    for threshold in (0.39, 0.4, 0.5, 0.6, 0.61):
        assert np.mean(child <= threshold) == pytest.approx(
            np.mean(pair <= threshold), abs=0.02
        )


# Pair i is made of the agents listed in row i of `mating`
_LISTED_PARENTS = """
__device__ inline void select_parents(
    int pair, const unsigned int words[4], const int* mating, int mating_size,
    int* first, int* second
) {
    *first = mating[pair * mating_size];
    *second = mating[pair * mating_size + 1];
}
"""

_RANDOM_PARENTS = """
__device__ inline void select_parents(
    int pair, const unsigned int words[4], const int* mating, int mating_size,
    int* first, int* second
) {
    distinct_pair(words, mating_size, first, second);
}
"""


def _cuda_space(cp, n_agents, dtype="float32"):
    env = Environment("cupy", dtype)
    space = HyperComplexSpace(
        n_agents=n_agents,
        n_variables=5,
        n_dimensions=4,
        n_objectives=2,
        env=env,
        tensorized=True,
    )
    space.X[...] = cp.random.random(space.X.shape)
    return space


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_children", [1, 2])
def test_cuda_variation_parents(n_children, dtype):
    cp = _cupy_or_skip()
    space = _cuda_space(cp, 30, dtype)
    mating = np.random.randint(0, 30, (12, 2)).astype(np.int32)

    # Without crossover and mutation, the children are copies of their parents
    variation = CudaVariation(space, 12, n_children, _LISTED_PARENTS)
    offspring = variation(
        space.X,
        SBXCrossoverTensor(space.env, rate=0.0),
        PolynomialMutationTensor(space.env, rate=0.0),
        cp.asarray(mating),
        2,
    )

    assert offspring.dtype == dtype
    expected = space.X.get()[mating.T[:n_children].ravel()]
    np.testing.assert_array_equal(offspring.get(), expected)


def test_cuda_variation_random_parents():
    cp = _cupy_or_skip()
    space = _cuda_space(cp, 6)
    X = space.X.get()
    operators = (
        SBXCrossoverTensor(space.env, rate=0.0),
        PolynomialMutationTensor(space.env, rate=0.0),
    )

    def parents(n):
        variation = CudaVariation(space, 5000, 2, _RANDOM_PARENTS)
        children = variation(space.X, *operators, cp.zeros(1, np.int32), n).get()
        copied = (children[:, None] == X).all(axis=(2, 3))
        return copied.argmax(axis=1).reshape(2, -1)

    # Every ordered pair of different agents is equally likely
    first, second = parents(6)
    assert np.all(first != second)
    counts = np.bincount(6 * first + second, minlength=36)
    np.testing.assert_allclose(counts[counts > 0], 5000 / 30, rtol=0.35)
    assert np.count_nonzero(counts) == 30

    # A single candidate mates with itself
    assert np.all(parents(1) == 0)


def test_cuda_variation_random_numbers():
    cp = _cupy_or_skip()
    space = _cuda_space(cp, 30)
    operators = SBXCrossoverTensor(space.env), PolynomialMutationTensor(space.env)

    def run(seed):
        cp.random.seed(seed)
        variation = CudaVariation(space, 15, 2, _RANDOM_PARENTS)
        mating = cp.zeros(1, np.int32)
        return [variation(space.X, *operators, mating, 30).get() for _ in range(2)]

    first, second = run(0)
    np.testing.assert_array_equal([first, second], run(0))
    assert np.any(first != second)
    assert np.any(first != run(1)[0])


def test_cuda_variation_supports():
    env = Environment("numpy", "float64")
    sbx, mutation = SBXCrossoverTensor(env), PolynomialMutationTensor(env)

    class CustomMutation(PolynomialMutationTensor):
        pass

    assert CudaVariation.supports(sbx, mutation)
    assert not CudaVariation.supports(ArithmeticCrossoverTensor(env), mutation)
    assert not CudaVariation.supports(sbx, CustomMutation(env))
