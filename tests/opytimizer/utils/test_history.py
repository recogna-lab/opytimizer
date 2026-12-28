import random

import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Function, agent
from opytimizer.core.graph.primitive_set import PrimitiveSet
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.single_objective.evolutionary import GP, GSGP
from opytimizer.spaces import GraphSpace, TreeSpace
from opytimizer.utils import history
from opytimizer.visualization import plot_convergence


def test_history_save_agents():
    new_history = history.History()

    assert new_history.save_agents is False


def test_history_save_agents_setter():
    new_history = history.History()

    try:
        new_history.save_agents = "a"
    except:
        new_history.save_agents = True

    assert new_history.save_agents is True


def test_history_dump():
    new_history = history.History(save_agents=True)

    agents = [
        agent.Agent(
            n_variables=2,
            n_dimensions=1,
            n_objectives=1,
            lower_bound=[0, 0],
            upper_bound=[1, 1],
        )
        for _ in range(5)
    ]

    new_history.dump(agents=agents, best_agent=agents[4], value=0)

    assert len(new_history.agents) > 0
    assert len(new_history.best_agent) > 0
    assert new_history.value[0] == 0

    new_history = history.History(save_agents=False)

    new_history.dump(agents=agents)

    assert hasattr(new_history, "agents") is False


def test_history_get_convergence():
    new_history = history.History(save_agents=True)

    agents = [
        agent.Agent(
            n_variables=2,
            n_dimensions=1,
            n_objectives=1,
            lower_bound=[0, 0],
            upper_bound=[1, 1],
        )
        for _ in range(5)
    ]

    new_history.dump(
        agents=agents, best_agent=agents[4], local_position=agents[0].position, value=0
    )
    new_history.dump(
        agents=agents, best_agent=agents[4], local_position=agents[0].position, value=0
    )

    try:
        agents_pos, agents_fit = new_history.get_convergence(key="agents", index=5)
    except:
        agents_pos, agents_fit = new_history.get_convergence(key="agents", index=0)

    assert agents_pos.shape == (2, 2)
    assert agents_fit.shape == (2,)

    best_agent_pos, best_agent_fit = new_history.get_convergence(key="best_agent")

    assert best_agent_pos.shape == (2, 2)
    assert best_agent_fit.shape == (2,)

    try:
        local_position = new_history.get_convergence(key="local_position", index=5)
    except:
        local_position = new_history.get_convergence(key="local_position")

    assert local_position.shape == (2,)

    value = new_history.get_convergence(key="value")

    assert value.shape == (2,)


@pytest.mark.parametrize("optimizer", [GP, GSGP])
def test_history_trees(optimizer, tmp_path):
    np.random.seed(0)
    random.seed(0)

    x = np.linspace(-1, 1, 10)
    pset = PrimitiveSet(name="history", root_type=np.ndarray)
    pset.add_primitive(np.add, (np.ndarray, np.ndarray), np.ndarray, name="add")
    pset.add_primitive(np.multiply, (np.ndarray, np.ndarray), np.ndarray, name="mul")
    pset.add_terminal(value=x, output_type=np.ndarray, name="x")
    pset.validate()

    def error(tree):
        return np.mean(np.abs(tree.evaluate() - (x**3 + x)))

    space = TreeSpace(n_agents=10, n_objectives=1, pset=pset, max_depth=3)
    opt = Opytimizer(
        space, optimizer(), Function(error), save_history=True, save_agents=True
    )
    opt.start(MaxIterations(10))

    assert len(opt.history.best_agent) == len(opt.history.agents) == 10

    # Every stored tree still has the fitness that was stored with it
    for tree, fit in opt.history.best_agent + sum(opt.history.agents, []):
        assert error(tree) == pytest.approx(np.ravel(fit)[0], abs=1e-6)

    # Stored trees are independent from the ones that are being optimized
    alive = {id(a.position) for a in space.agents} | {id(space.best_agent.position)}
    assert not alive & {id(tree) for tree, _ in opt.history.best_agent}

    trees, fits = opt.history.get_convergence("best_agent")
    assert len(trees) == len(fits) == 10
    assert np.all(np.diff(fits.astype(float)) <= 0)

    trees, fits = opt.history.get_convergence("agents", index=3)
    assert len(trees) == len(fits) == 10

    plot_convergence(opt.history.best_agent)

    opt.save(str(tmp_path / "task.pkl"))
    loaded = Opytimizer.load(str(tmp_path / "task.pkl"))
    assert len(loaded.history.best_agent) == 10


def test_history_graphs():
    space = GraphSpace(n_agents=3, n_nodes=5, n_objectives=1, edge_prob=1.0)
    new_history = history.History(save_agents=True)
    new_history.dump(agents=space.agents, best_agent=space.best_agent)

    graph, _ = new_history.best_agent[0]
    n_edges = len(graph.edges)
    assert n_edges > 0

    space.best_agent.position.edges.clear()
    assert len(graph.edges) == n_edges
