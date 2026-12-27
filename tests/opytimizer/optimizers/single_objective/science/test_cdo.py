import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Function, MaxIterations
from opytimizer.optimizers.single_objective.science import cdo
from opytimizer.spaces import HyperComplexSpace, search


def test_cdo_update():
    def square(x):
        return np.sum(x**2)

    new_cdo = cdo.CDO()

    search_space = search.SearchSpace(
        n_agents=20,
        n_variables=2,
        n_objectives=1,
        lower_bound=[0, 0],
        upper_bound=[10, 10],
    )

    new_cdo.compile(search_space)

    new_cdo.update(search_space, square, iteration=1, n_iterations=20)


def test_quantum_cdo_keeps_position_shape_and_bounds():
    np.random.seed(0)
    lower, upper = np.array([-5, 0, 10]), np.array([-1, 2, 30])
    space = search.SearchSpace(
        n_agents=20,
        n_variables=3,
        n_objectives=1,
        lower_bound=lower,
        upper_bound=upper,
    )
    runner = Opytimizer(
        space,
        cdo.QuantumCDO({"superposition_rate": 1.0}),
        Function(lambda x: float(np.sum(x**2))),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(20))

    for agent in [*space.agents, space.best_agent]:
        assert agent.position.shape == (3, 1)
        assert np.all(agent.position >= lower[:, np.newaxis])
        assert np.all(agent.position <= upper[:, np.newaxis])
        assert np.isclose(np.sum(agent.position**2), agent.fit)


def test_quantum_position():
    np.random.seed(0)
    space = search.SearchSpace(4, 3, 1, [-5, 0, 10], [-1, 2, 30])
    optimizer = cdo.QuantumCDO({"quantum_radius": 100.0})

    position = optimizer.quantum_position(space.agents[0].position, space)

    assert position.shape == (3, 1)
    assert np.all(position >= space.lb[:, np.newaxis])
    assert np.all(position <= space.ub[:, np.newaxis])


def test_quantum_cdo_hyper_complex_space():
    np.random.seed(0)
    space = HyperComplexSpace(20, 3, 4, 1)
    runner = Opytimizer(
        space,
        cdo.QuantumCDO({"superposition_rate": 1.0}),
        Function(lambda x: float(np.sum(x**2))),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(20))

    for agent in space.agents:
        assert agent.position.shape == (3, 4)
        assert np.isclose(np.sum(agent.position**2), agent.fit)


def _asymmetric_space(n_agents=20):
    return search.SearchSpace(n_agents, 4, 1, [-5, 0, 10, 1], [-1, 2, 30, 3])


def test_obcdo_opposite_positions():
    np.random.seed(0)
    space = _asymmetric_space()
    position = space.agents[0].position
    opposite = np.array([-6, 2, 40, 4])[:, np.newaxis] - position
    optimizer = cdo.OBCDO({"generalized_factor": 1.0})

    assert np.allclose(optimizer.get_opposite_position(position, space), opposite)
    assert np.allclose(
        optimizer.get_generalized_opposite_position(position, space), opposite
    )
    assert np.allclose(
        optimizer.get_center_opposite_position(position, space), opposite
    )

    quasi = optimizer.get_quasi_opposite_position(position, space)
    middle = (position + opposite) / 2
    assert quasi.shape == (4, 1)
    assert np.all(quasi >= np.minimum(middle, opposite))
    assert np.all(quasi <= np.maximum(middle, opposite))


def test_obcdo_partial_opposite_position():
    np.random.seed(0)
    space = _asymmetric_space()
    position = space.agents[0].position
    opposite = np.array([-6, 2, 40, 4])[:, np.newaxis] - position

    partial = cdo.OBCDO({}).get_partial_opposite_position(position, space)

    is_opposed = np.isclose(partial, opposite)
    assert partial.shape == (4, 1)
    assert np.sum(is_opposed) == 2
    assert np.allclose(partial[~is_opposed], position[~is_opposed])


@pytest.mark.parametrize(
    "strategy",
    [
        "adaptive",
        "basic",
        "quasi",
        "generalized",
        "partial",
        "center",
        "enhanced",
        "time_varying",
        "elite",
    ],
)
@pytest.mark.parametrize("hyper_complex", [False, True])
def test_obcdo_keeps_position_shape_and_bounds(strategy, hyper_complex):
    np.random.seed(0)
    space = HyperComplexSpace(20, 4, 3, 1) if hyper_complex else _asymmetric_space()
    runner = Opytimizer(
        space,
        cdo.OBCDO({"obl_strategy": strategy, "obl_rate": 1.0, "max_obl_rate": 1.0}),
        Function(lambda x: float(np.sum(x**2))),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(20))

    for agent in [*space.agents, space.best_agent]:
        assert agent.position.shape == (4, 3 if hyper_complex else 1)
        assert np.all(agent.position >= space.lb[:, np.newaxis])
        assert np.all(agent.position <= space.ub[:, np.newaxis])
        assert np.isclose(np.sum(agent.position**2), agent.fit)
