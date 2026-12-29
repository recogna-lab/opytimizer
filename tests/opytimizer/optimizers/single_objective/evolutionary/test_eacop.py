import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.benchmarks import Ackley, Rosenbrock, Sphere
from opytimizer.core import Environment, Function
from opytimizer.core.stopping import MaxEvaluations
from opytimizer.optimizers.single_objective.evolutionary import eacop
from opytimizer.spaces import search
from opytimizer.utils import exception as e
from opytimizer.utils.callback import Callback

CPU = [eacop.IEACOP, eacop.BEACOP]
TENSOR = [eacop.IEACOPTensor, eacop.BEACOPTensor]


def _run(cls, problem, n_agents, max_evals, seed, env=None, **kwargs):
    """Runs a seeded search on [-100, 100]^D, logging (evaluations, best) per step."""
    log = []

    class Logger(Callback):
        def on_iteration_end(self, iteration, opt_model):
            fit = opt_model.space.best_agent.fit
            fit = fit.get() if hasattr(fit, "get") else fit
            log.append((opt_model.n_evals, float(np.asarray(fit).reshape(-1)[0])))

    d = problem.n_variables
    tensor = env is not None
    space = search.SearchSpace(
        n_agents, d, 1, [-100.0] * d, [100.0] * d, env=env, tensorized=tensor
    )
    runner = Opytimizer(
        space,
        cls(**kwargs),
        Function(problem),
        enable_logging=False,
        show_progress=False,
    )

    np.random.seed(seed)
    runner.start(MaxEvaluations(max_evals), callbacks=[Logger()])

    return runner, log


def test_eacop_population_size():
    assert eacop.population_size(1) == 4
    assert eacop.population_size(10) == 12
    assert eacop.population_size(30) == 18
    assert eacop.IEACOP.population_size(50) == 24


@pytest.mark.parametrize("cls", CPU, ids=lambda c: c.__name__)
def test_eacop_params(cls):
    opt = cls(
        params={"n_change": 5, "epsilon": 1e-4}, n2=3, optimization_method="Powell"
    )

    assert (opt.n_change, opt.epsilon, opt.n2) == (5, 1e-4, 3)
    assert opt.optimization_method == "Powell"

    for name, value in [
        ("n_change", 0),
        ("n_change", 1.5),
        ("epsilon", -1.0),
        ("balance", 2.0),
        ("n2", 0),
        ("coeff", -1),
        ("creation_method", "gaussian"),
        ("optimization_method", 3),
        ("seed", "a"),
    ]:
        with pytest.raises((e.TypeError, e.ValueError)):
            setattr(opt, name, value)


@pytest.mark.parametrize("cls", CPU, ids=lambda c: c.__name__)
def test_eacop_compile_checks(cls):
    with pytest.raises(e.ValueError):
        cls().compile(search.SearchSpace(2, 3, 1, [-1.0] * 3, [1.0] * 3))

    with pytest.raises(e.ValueError):
        cls(coeff=4).compile(search.SearchSpace(6, 3, 1, [-1.0] * 3, [1.0] * 3))

    with pytest.raises(e.ValueError):
        cls(creation_method="logarithmic").compile(
            search.SearchSpace(4, 3, 1, [0.0] * 3, [1.0] * 3)
        )


# Trajectories of the official iEACOP.py / bEACOP.py (random module drawing from
# np.random) on [-100, 100]^6 with 8 individuals, 6000 evaluations and seed 21.
# Each one holds a step, and its number of evaluations and best fitness. The steps come
# before the local search converges: from there on, rounding errors, which depend on the
# platform and on the versions of numpy and scipy, lead to different trajectories.
REFERENCE = {
    ("IEACOP", "Rosenbrock"): (41, 4985, 2.3181884079019727e-07),
    ("IEACOP", "Ackley"): (41, 2457, 5.637590785575853),
    ("BEACOP", "Rosenbrock"): (6, 7048, 2.432765656167315e-07),
    ("BEACOP", "Ackley"): (2, 539, 19.999993881953888),
}


@pytest.mark.parametrize("key", list(REFERENCE), ids=lambda k: "-".join(k))
def test_eacop_matches_reference_code(key):
    cls = getattr(eacop, key[0])
    problem = {"Rosenbrock": Rosenbrock, "Ackley": Ackley}[key[1]](6)

    _, log = _run(cls, problem, 8, 6000, 21)
    step, n_evals, fit = REFERENCE[key]

    # The local search may stop a few evaluations earlier or later
    assert np.isclose(log[step][0], n_evals, rtol=0.02)
    assert np.isclose(log[step][1], fit, rtol=1e-3, atol=0)


@pytest.mark.parametrize("cls", CPU, ids=lambda c: c.__name__)
def test_eacop_run_state(cls):
    runner, log = _run(cls, Sphere(5), 8, 3000, 0)
    space = runner.space
    fits = [float(agent.fit) for agent in space.agents]

    assert log[-1][0] >= 3000 > log[-2][0]
    assert fits == sorted(fits)
    assert float(space.best_agent.fit) <= fits[0]
    assert np.isclose(
        float(space.best_agent.fit), float(Sphere(5)(space.best_agent.position))
    )
    # Runs are reproducible from the numpy seed
    assert _run(cls, Sphere(5), 8, 3000, 0)[1] == log


def test_beacop_leaves_second_bound_unclipped():
    # The second bound lies between the parents, so it can only leave the box
    # when a parent does (e.g., after an unbounded local search)
    space = search.SearchSpace(3, 1, 1, [-1.0], [1.0])
    X = np.array([[1.5], [0.0], [0.0]])
    R = np.full((3, 2, 1), 0.5)

    children = {}
    for cls in CPU:
        opt = cls()
        opt.compile(space)
        children[cls.__name__] = opt._combine(X, R)

    # Pair (2, 0): c1 = 0 and c2 = 1.5, clipped to 1 by iEACOP only
    assert children["IEACOP"][2, 0, 0] == pytest.approx(0.5)
    assert children["BEACOP"][2, 0, 0] == pytest.approx(0.75)
    # Elsewhere both variants agree
    mask = np.ones_like(children["IEACOP"], dtype=bool)
    mask[2, 0, 0] = False
    assert np.allclose(children["IEACOP"][mask], children["BEACOP"][mask])


@pytest.mark.parametrize("cls", TENSOR, ids=lambda c: c.__name__)
def test_eacop_tensor_numpy(cls):
    env = Environment("numpy", "float64")
    runner, log = _run(cls, Sphere(5, env=env), 8, 4000, 1, env=env)
    best = float(np.asarray(runner.space.best_agent.fit))

    assert log[-1][0] >= 4000
    assert best < 1e-6
    assert np.isclose(
        best, float(Sphere(5)(np.asarray(runner.space.best_agent.position)))
    )


@pytest.mark.parametrize("cls", TENSOR, ids=lambda c: c.__name__)
def test_eacop_tensor_operators_match_cpu(cls):
    env = Environment("numpy", "float64")
    space = search.SearchSpace(5, 3, 1, [-2.0] * 3, [2.0] * 3, env=env, tensorized=True)
    cpu_space = search.SearchSpace(5, 3, 1, [-2.0] * 3, [2.0] * 3)

    ten, cpu = (
        cls(),
        {"IEACOPTensor": eacop.IEACOP, "BEACOPTensor": eacop.BEACOP}[cls.__name__](),
    )
    ten.compile(space)
    cpu.compile(cpu_space)

    rng = np.random.default_rng(0)
    X, R = rng.uniform(-2, 2, (5, 3)), rng.random((5, 4, 3))

    assert np.allclose(ten._combine(X, R), cpu._combine(X, R))
    assert np.allclose(
        ten._beyond_step(X[:2], X[2:4], np.array([[1.0], [0.5]]), R[0, :2]),
        np.stack(
            [
                cpu._beyond_step(X[k], X[k + 2], lam, R[0, k])
                for k, lam in [(0, 1.0), (1, 0.5)]
            ]
        ),
    )


@pytest.mark.parametrize("cls", TENSOR, ids=lambda c: c.__name__)
def test_eacop_tensor_gpu(cls):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device available")

    env = Environment("cupy", "float32")
    cp.random.seed(0)
    runner, log = _run(cls, Sphere(5, env=env), 8, 2000, 0, env=env)

    assert log[-1][0] >= 2000
    assert log[-1][1] < 1.0
