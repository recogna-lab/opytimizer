import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.core import Environment, Function, MaxIterations
from opytimizer.optimizers.multi_objective import evolutionary as mo
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2Tensor
from opytimizer.optimizers.multi_objective.evolutionary.moead import MOEAD_DE
from opytimizer.optimizers.single_objective import evolutionary as so
from opytimizer.optimizers.single_objective.evolutionary import (
    AGGEATensor,
    BEACOPTensor,
    BEATensor,
    CMAESTensor,
    DETensor,
    LSHADETensor,
    LSRTDETensor,
)
from opytimizer.optimizers.single_objective.misc import CEM, DOA, NDS
from opytimizer.optimizers.single_objective.population import LOA
from opytimizer.optimizers.single_objective.science import WWO, cdo
from opytimizer.optimizers.single_objective.social import BSO, CI
from opytimizer.optimizers.single_objective.swarm import PSOTensor
from opytimizer.optimizers.single_objective.swarm.fso import FSO
from opytimizer.optimizers.single_objective.swarm.pso import SAVPSO, VPSO
from opytimizer.spaces import hyper_complex


def test_hyper_complex_initialize_agents():
    new_hyper_complex_space = hyper_complex.HyperComplexSpace(1, 1, 1, 1)

    assert new_hyper_complex_space.agents[0].position[0][0] > 0


def test_hyper_complex_clip_by_bound():
    new_hyper_complex_space = hyper_complex.HyperComplexSpace(1, 1, 1, 1)

    new_hyper_complex_space.agents[0].position[0][0] = 20

    new_hyper_complex_space.clip_by_bound()

    assert new_hyper_complex_space.agents[0].position[0][0] != 20


@pytest.fixture(params=["numpy", "cupy"])
def env(request):
    if request.param == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            cp.cuda.runtime.getDeviceCount()
        except Exception:
            pytest.skip("CUDA device not available")

    return Environment(request.param, "float32")


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


@pytest.mark.parametrize("n_dimensions", [1, 4])
@pytest.mark.parametrize("n_objectives", [1, 2])
def test_hyper_complex_tensor(env, n_objectives, n_dimensions):
    space = hyper_complex.HyperComplexSpace(
        50, 3, n_dimensions, n_objectives, env=env, tensorized=True
    )

    X = _to_numpy(space.X)
    assert X.shape == (50, 3, n_dimensions)
    assert X.min() >= 0 and X.max() <= 1
    assert len(np.unique(X)) > 0.9 * X.size

    space.X[0] = 20
    space.X[1] = -20
    space.clip_by_bound()

    X = _to_numpy(space.X)
    assert np.all(X[0] == 1) and np.all(X[1] == 0)


@pytest.mark.parametrize(
    "optimizer",
    [
        AGGEATensor,
        BEACOPTensor,
        BEATensor,
        CMAESTensor,
        DETensor,
        LSHADETensor,
        LSRTDETensor,
        NSGA2Tensor,
        PSOTensor,
    ],
)
def test_hyper_complex_tensor_optimization(env, optimizer):
    n_objectives = 2 if optimizer is NSGA2Tensor else 1

    def function(x):
        f = (x**2).sum(axis=(1, 2))
        return f if n_objectives == 1 else env.xp.stack([f, -f], axis=1)

    env.xp.random.seed(0)
    space = hyper_complex.HyperComplexSpace(
        20, 3, 4, n_objectives, env=env, tensorized=True
    )

    # Different bounds expose any mismatch between variables and dimensions
    lb, ub = np.array([0.0, 10.0, 20.0]), np.array([1.0, 11.0, 21.0])
    space.lb, space.ub = env.xp.asarray(lb), env.xp.asarray(ub)
    space.X += space.lb.reshape(1, 3, 1).astype(space.X.dtype)

    runner = Opytimizer(
        space,
        optimizer(),
        Function(function),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(5))

    X = _to_numpy(space.X)
    assert X.shape[1:] == (3, 4)
    assert np.all(X >= lb.reshape(-1, 1)) and np.all(X <= ub.reshape(-1, 1))
    assert space.agents[0].position.shape == (3, 4)

    if n_objectives == 1:
        best = _to_numpy(space.best_agent.position)
        assert best.shape == (3, 4)
        fit = float(np.squeeze(_to_numpy(space.best_agent.fit)))
        np.testing.assert_allclose((best**2).sum(), fit, rtol=1e-4)


WEIGHTS = np.stack([np.linspace(0.01, 0.99, 24), np.linspace(0.99, 0.01, 24)], axis=1)


@pytest.mark.parametrize("n_dimensions", [1, 4])
@pytest.mark.parametrize(
    "optimizer, params, n_objectives",
    [
        (so.AGGEA, {}, 1),
        (so.BEA, {}, 1),
        (so.CE, {}, 1),
        (so.OBCE, {}, 1),
        (so.GA, {}, 1),
        (so.GOGHS, {}, 1),
        (so.LSHADE, {}, 1),
        (so.LSRTDE, {}, 1),
        (CEM, {}, 1),
        (DOA, {}, 1),
        (NDS, {}, 1),
        (LOA, {}, 1),
        (WWO, {}, 1),
        (cdo.OBCDO, {}, 1),
        (cdo.ChaoticCDO, {}, 1),
        (cdo.MultiReactorCDO, {}, 1),
        (cdo.AdaptiveCDO, {}, 1),
        (cdo.QuantumCDO, {}, 1),
        (BSO, {}, 1),
        (CI, {}, 1),
        (FSO, {}, 1),
        (SAVPSO, {}, 1),
        (VPSO, {}, 1),
        (mo.KnEA, {}, 2),
        (mo.MOCE, {}, 2),
        (mo.OBMOCE, {}, 2),
        (mo.NSGA2, {}, 2),
        (mo.NSGA3, {"reference_points": WEIGHTS}, 2),
        (mo.SPEA2, {}, 2),
        (mo.RVEA, {"reference_vectors": WEIGHTS, "max_generations": 15}, 2),
        (mo.MOEAD, {"weight_vectors": WEIGHTS, "neighborhood_size": 5}, 2),
        (MOEAD_DE, {"weight_vectors": WEIGHTS}, 2),
        (mo.MOEAD_CMAES, {"weight_vectors": WEIGHTS}, 2),
        (mo.MOEAD_OnePlusOneCMA, {"weight_vectors": WEIGHTS}, 2),
    ],
)
def test_hyper_complex_optimization(optimizer, params, n_objectives, n_dimensions):
    def function(x):
        assert x.shape == (3, n_dimensions)
        f = np.sum(x**2)
        return f if n_objectives == 1 else np.array([f, -f])

    np.random.seed(0)
    # Prides need enough lions to be kept balanced
    n_agents = 100 if optimizer is LOA else 24
    space = hyper_complex.HyperComplexSpace(n_agents, 3, n_dimensions, n_objectives)

    # Different bounds expose any mismatch between variables and dimensions
    lb, ub = np.array([0.0, 10.0, 20.0]), np.array([1.0, 11.0, 21.0])
    space.lb, space.ub = lb, ub
    agents = space.agents + ([space.best_agent] if n_objectives == 1 else [])
    for agent in agents:
        agent.lb, agent.ub = lb.copy(), ub.copy()
        agent.position = agent.position + lb[:, np.newaxis]

    runner = Opytimizer(
        space,
        optimizer(**params),
        Function(function),
        enable_logging=False,
        show_progress=False,
    )
    runner.start(MaxIterations(15))

    for agent in space.agents:
        assert agent.position.shape == (3, n_dimensions)
        assert np.all(agent.position >= lb[:, np.newaxis] - 1e-5)
        assert np.all(agent.position <= ub[:, np.newaxis] + 1e-5)

    if n_objectives == 1:
        best = space.best_agent
        fit = float(np.squeeze(best.fit))
        np.testing.assert_allclose(np.sum(best.position**2), fit, rtol=1e-4)
