import json

import numpy as np
import pytest

from opytimizer import Opytimizer
from opytimizer.benchmarks import CEC2022F1, DTLZ2, Sphere
from opytimizer.core import Environment, Function, MaxEvaluations, MaxIterations
from opytimizer.functions import ConstrainedFunction, WeightedFunction
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2
from opytimizer.optimizers.single_objective.evolutionary import DE, LSHADE
from opytimizer.optimizers.single_objective.swarm import PSO, PSOTensor
from opytimizer.spaces import HyperComplexSpace, SearchSpace
from opytimizer.utils.ioh import IOHLogger


class Recorder:
    """Stores every evaluated solution, in order."""

    def __init__(self, problem):
        self.problem = problem
        self.x, self.y = [], []

    def __call__(self, x):
        out = self.problem(x)
        host = [a.get() if hasattr(a, "get") else np.asarray(a) for a in (x, out)]
        self.x.extend(np.array(host[0]).reshape(-1, self.problem.n_variables))
        self.y.extend(np.array(host[1], dtype=float).reshape(-1))
        return out


def _start(
    optimizer, function, problem, callbacks, stop=None, tensorized=False, env=None
):
    space = SearchSpace(
        10,
        problem.n_variables,
        problem.n_objectives,
        problem.lower_bound,
        problem.upper_bound,
        tensorized=tensorized,
        env=env,
    )
    runner = Opytimizer(
        space, optimizer, function, enable_logging=False, show_progress=False
    )
    runner.start(stop or MaxIterations(20), callbacks=callbacks)

    return runner


def _read(path):
    """Reads a folder following the rules of IOHanalyzer."""
    experiments = []
    for file in sorted(path.glob("*.json")):
        meta = json.loads(file.read_text())
        for scenario in meta["scenarios"]:
            runs = []
            for line in (path / scenario["path"]).read_text().splitlines():
                if not line[0].isdigit():
                    header = line.split(" ")
                    runs.append([])
                else:
                    runs[-1].append([float(v) for v in line.split(" ")])
                    assert len(runs[-1][-1]) == len(header)
            assert len(runs) == len(scenario["runs"])
            scenario["data"], scenario["header"] = runs, header
        experiments.append(meta)

    return experiments


def _expected_rows(y):
    """Improvements plus the last evaluation, computed from every evaluation."""
    rows, best = [], np.inf
    for i, value in enumerate(y, start=1):
        if value < best:
            best = value
            rows.append([i, value])
    if rows[-1][0] != len(y):
        rows.append([len(y), y[-1]])

    return rows


@pytest.mark.parametrize(
    "optimizer, tensorized",
    [(PSO, False), (DE, False), (LSHADE, False), (PSOTensor, True)],
)
def test_rows_match_the_evaluations(tmp_path, optimizer, tensorized):
    np.random.seed(0)
    problem = Sphere(n_variables=3)
    recorder = Recorder(problem)
    logger = IOHLogger(tmp_path, "A", store_positions=True)
    _start(
        optimizer(),
        Function(recorder),
        problem,
        [logger.run(function_id=1, function_name="Sphere")],
        tensorized=tensorized,
    )

    (experiment,) = _read(logger.path)
    (scenario,) = experiment["scenarios"]
    data = np.array(scenario["data"][0])
    np.testing.assert_allclose(data[:, :2], _expected_rows(recorder.y), rtol=1e-6)

    assert scenario["header"] == ["evaluations", "raw_y", "x0", "x1", "x2"]
    for row in data:
        np.testing.assert_allclose(row[2:], recorder.x[int(row[0]) - 1], rtol=1e-6)

    run = scenario["runs"][0]
    best = int(np.argmin(recorder.y))
    assert run["evals"] == len(recorder.y)
    assert run["best"]["evals"] == best + 1
    np.testing.assert_allclose(run["best"]["y"], recorder.y[best], rtol=1e-6)
    np.testing.assert_allclose(run["best"]["x"], recorder.x[best], rtol=1e-6)


def test_gpu_rows_match_the_evaluations(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CUDA device not available")

    env = Environment("cupy", "float64")
    problem = Sphere(n_variables=3, env=env)
    recorder = Recorder(problem)
    logger = IOHLogger(tmp_path, "A")
    _start(
        PSOTensor(),
        Function(recorder),
        problem,
        [logger.run(function_id=1)],
        tensorized=True,
        env=env,
    )

    (experiment,) = _read(logger.path)
    scenario = experiment["scenarios"][0]
    np.testing.assert_allclose(scenario["data"][0], _expected_rows(recorder.y))
    best = int(np.argmin(recorder.y))
    np.testing.assert_allclose(scenario["runs"][0]["best"]["x"], recorder.x[best])


def test_logging_does_not_change_the_search(tmp_path):
    problem = Sphere(n_variables=3)
    logger = IOHLogger(tmp_path, "A")
    fits = []
    for callbacks in ([], [logger.run(function_id=1)]):
        np.random.seed(1)
        runner = _start(PSO(), Function(problem), problem, callbacks)
        fits.append(float(np.asarray(runner.space.best_agent.fit).reshape(-1)[0]))

    assert fits[0] == fits[1]


def test_runs_dimensions_and_functions_are_grouped(tmp_path):
    logger = IOHLogger(tmp_path, "PSO", suite="CEC2022", algorithm_info="w=0.7")
    for problem in (CEC2022F1(n_variables=2), CEC2022F1(n_variables=10)):
        for seed in range(3):
            _start(
                PSO(),
                Function(problem),
                problem,
                [logger.run(instance=2, seed=seed)],
                stop=MaxEvaluations(50),
            )
    sphere = Sphere(n_variables=2)
    _start(PSO(), Function(sphere), sphere, [logger.run(function_id=50, seed=0)])

    first, second = _read(logger.path)
    assert (first["function_id"], first["function_name"]) == (1, "CEC2022F1")
    assert first["suite"] == "CEC2022"
    assert first["algorithm"] == {"name": "PSO", "info": "w=0.7"}
    assert first["run_attributes"] == ["seed"]
    assert [s["dimension"] for s in first["scenarios"]] == [2, 10]
    for scenario in first["scenarios"]:
        assert [r["seed"] for r in scenario["runs"]] == [0, 1, 2]
        assert {r["evals"] for r in scenario["runs"]} == {50}
        assert {r["instance"] for r in scenario["runs"]} == {2}
    assert (second["function_id"], second["function_name"]) == (50, "Sphere")


def test_relative_to_optimum(tmp_path):
    problem = CEC2022F1(n_variables=2)
    values = []
    for relative in (False, True):
        np.random.seed(0)
        logger = IOHLogger(tmp_path, "A", relative_to_optimum=relative)
        _start(PSO(), Function(problem), problem, [logger.run()])
        values.append(_read(logger.path)[0]["scenarios"][0]["runs"][0]["best"]["y"])

    assert np.isclose(values[0] - values[1], problem.optimal_value)

    logger = IOHLogger(tmp_path, "A", relative_to_optimum=True)
    with pytest.raises(Exception, match="optimal_value"):
        _start(
            PSO(),
            Function(lambda x: np.sum(x**2)),
            problem,
            [logger.run(function_id=1)],
        )


def test_existing_folder_is_not_overwritten(tmp_path):
    problem = Sphere(n_variables=2)
    paths = []
    for _ in range(3):
        logger = IOHLogger(tmp_path, "My algorithm/1")
        assert logger.path is None
        _start(PSO(), Function(problem), problem, [logger.run(function_id=1)])
        paths.append(logger.path.name)

    assert paths == ["My_algorithm_1", "My_algorithm_1-1", "My_algorithm_1-2"]


def test_function_subclasses_and_hyper_complex(tmp_path):
    problem = Sphere(n_variables=2)
    logger = IOHLogger(tmp_path, "A")
    functions = [
        ConstrainedFunction(lambda x: np.sum(x**2), [lambda x: False], penalty=1.0),
        WeightedFunction([lambda x: np.sum(x**2), lambda x: np.sum(x)], [0.5, 0.5]),
    ]
    for i, function in enumerate(functions, start=1):
        run = logger.run(function_id=i, function_name=f"F{i}")
        runner = _start(PSO(), function, problem, [run])
        summary = _read(logger.path)[i - 1]["scenarios"][0]["runs"][0]
        assert summary["evals"] == runner.n_evals
        best = float(np.asarray(runner.space.best_agent.fit).reshape(-1)[0])
        assert np.isclose(summary["best"]["y"], best)

    space = HyperComplexSpace(10, 3, 4, 1)
    runner = Opytimizer(
        space,
        PSO(),
        Function(lambda x: np.sum(x**2)),
        enable_logging=False,
        show_progress=False,
    )
    run = logger.run(function_id=3, function_name="F3")
    runner.start(MaxIterations(2), callbacks=[run])
    scenario = _read(logger.path)[2]["scenarios"][0]
    assert scenario["dimension"] == 12
    assert len(scenario["runs"][0]["best"]["x"]) == 12


def test_budget_exhaustion_is_recorded(tmp_path):
    problem = Sphere(n_variables=2)
    logger = IOHLogger(tmp_path, "A")
    function = Function(problem, budget=37)
    _start(PSO(), function, problem, [logger.run(function_id=1)])

    scenario = _read(logger.path)[0]["scenarios"][0]
    assert scenario["runs"][0]["evals"] == 37
    assert scenario["data"][0][-1][0] == 37


def test_non_finite_values(tmp_path):
    problem = Sphere(n_variables=2)
    logger = IOHLogger(tmp_path, "A")
    values = iter([np.nan, np.inf, 3.0, np.nan, 1.0] + [np.nan] * 1000)

    _start(
        PSO(),
        Function(lambda x: next(values)),
        problem,
        [logger.run(function_id=1, function_name="F")],
        stop=MaxIterations(1),
    )
    rows = _read(logger.path)[0]["scenarios"][0]["data"][0]
    assert rows == [[3, 3.0], [5, 1.0], [20, 1.0]]


def test_interrupted_run_leaves_no_trace(tmp_path):
    problem = Sphere(n_variables=2)
    logger = IOHLogger(tmp_path, "A")
    calls = []

    def unstable(x):
        calls.append(1)
        if len(calls) == 25:
            raise RuntimeError("failure")
        return np.sum(x**2)

    function = Function(unstable)
    with pytest.raises(RuntimeError):
        _start(PSO(), function, problem, [logger.run(function_id=1)])
    assert logger.path is None

    _start(PSO(), function, problem, [logger.run(function_id=1)])
    assert len(_read(logger.path)[0]["scenarios"][0]["runs"]) == 1
    assert function.observers == []


def test_invalid_usage(tmp_path):
    problem = Sphere(n_variables=2)
    logger = IOHLogger(tmp_path, "A")

    with pytest.raises(Exception, match="function_id"):
        _start(PSO(), Function(problem), problem, [logger.run(seed=0)])
    with pytest.raises(Exception, match="same attributes"):
        logger.run(function_id=1)
    with pytest.raises(Exception, match="reserved"):
        logger.run(evals=1)
    with pytest.raises(Exception, match="finite number"):
        logger.run(seed="a")
    with pytest.raises(Exception, match="integer"):
        logger.run(instance=1.5, seed=0)

    run = logger.run(function_id=1, seed=0)
    _start(PSO(), Function(problem), problem, [run])
    with pytest.raises(Exception, match="its own"):
        _start(PSO(), Function(problem), problem, [run])

    dtlz = DTLZ2(n_variables=12, n_objectives=3)
    with pytest.raises(Exception, match="single-objective"):
        _start(NSGA2(), Function(dtlz), dtlz, [logger.run(function_id=1, seed=0)])


def test_matches_the_official_logger(tmp_path):
    ioh = pytest.importorskip("ioh")
    np.random.seed(0)
    problem = Sphere(n_variables=3)
    logger = IOHLogger(tmp_path, "A", suite="unknown_suite", store_positions=True)
    recorders = [Recorder(problem) for _ in range(2)]
    for recorder in recorders:
        run = logger.run(function_id=1, function_name="Sphere")
        _start(PSO(), Function(recorder), problem, [run])

    official = ioh.logger.Analyzer(
        root=str(tmp_path),
        folder_name="official",
        algorithm_name="A",
        algorithm_info="",
        store_positions=True,
    )
    replay = ioh.get_problem("Sphere", 1, 3, ioh.ProblemClass.BBOB)
    values = iter(np.concatenate([r.y for r in recorders]).tolist())
    ioh.problem.wrap_real_problem(
        lambda x: next(values), "Replay", ioh.OptimizationType.MIN, -10, 10
    )
    replay = ioh.get_problem("Replay", 1, 3, ioh.ProblemClass.REAL)
    replay.attach_logger(official)
    for recorder in recorders:
        for x in recorder.x:
            replay(np.asarray(x, dtype=float))
        replay.reset()
    official.close()

    (ours,), (theirs,) = _read(logger.path), _read(tmp_path / "official")
    for key in ("suite", "maximization", "algorithm", "attributes"):
        assert ours[key] == theirs[key]
    assert set(theirs) - {"version"} <= set(ours)

    a, b = ours["scenarios"][0], theirs["scenarios"][0]
    assert a["header"] == b["header"] and a["dimension"] == b["dimension"]
    for rows, official_rows in zip(a["data"], b["data"]):
        # The official logger rounds the positions to 6 decimal places
        np.testing.assert_allclose(rows, official_rows, rtol=1e-6, atol=1e-6)
    for run, official_run in zip(a["runs"], b["runs"]):
        assert run["evals"] == official_run["evals"]
        assert run["best"]["evals"] == official_run["best"]["evals"]
        assert run["best"]["y"] == pytest.approx(official_run["best"]["y"])
