"""Exports optimization runs to the IOHprofiler data format.

The files can be loaded by IOHanalyzer and by any other tool that reads the output of
IOHexperimenter's `Analyzer` logger.

"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.utils import logging
from opytimizer.utils.callback import Callback, Opytimizer

logger = logging.get_logger(__name__)

# IOHexperimenter version whose `Analyzer` output is reproduced
_FORMAT_VERSION = "0.4.2"

# Keys that every run already has in the metadata file
_RESERVED_ATTRIBUTES = ("instance", "evals", "best")


def _to_host(array: Any) -> np.ndarray:
    """Returns `array` as a host numpy array."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def _file_name(name: str) -> str:
    """Replaces the characters that are not portable in file names."""
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", name).strip("_.") or "unnamed"


class IOHLogger:
    """Writes single-objective runs in the IOHprofiler format.

    Create one logger per algorithm and pass `logger.run(...)` to the callbacks of each
    `start`. A row is stored whenever the best value improves, plus the last evaluation
    of the run, indexed by the number of evaluations (initial population included).

    The files are updated at the end of each run, so an interrupted run leaves no trace.

    """

    def __init__(
        self,
        root: Union[str, os.PathLike],
        algorithm: str,
        suite: str = "opytimizer",
        algorithm_info: str = "",
        folder: Optional[str] = None,
        relative_to_optimum: bool = False,
        store_positions: bool = False,
    ) -> None:
        """Initialization method.

        Args:
            root: Directory that receives the folder of this logger.
            algorithm: Name of the algorithm, used to group the runs in the analysis.
            suite: Name of the benchmark suite.
            algorithm_info: Additional information about the algorithm.
            folder: Name of the folder. Defaults to the name of the algorithm. A number
                is appended if it already exists, so no previous data is overwritten.
            relative_to_optimum: Whether f(x) - f* is stored instead of f(x). The function
                should provide its `optimal_value`, as Opytimizer's benchmarks do.
            store_positions: Whether the positions of the stored rows are also written.

        """

        if not isinstance(algorithm, str) or not algorithm:
            raise e.TypeError("`algorithm` should be a non-empty string")

        self.root = Path(root)
        self.algorithm = algorithm
        self.suite = suite
        self.algorithm_info = algorithm_info
        self.folder = _file_name(folder or algorithm)
        self.relative_to_optimum = relative_to_optimum
        self.store_positions = store_positions

        self._path: Optional[Path] = None
        self._experiments: Dict[Tuple[int, str], Dict[str, Any]] = {}
        self._attribute_names: Optional[List[str]] = None

    @property
    def path(self) -> Optional[Path]:
        """Folder with the data (None until the first run ends)."""

        return self._path

    def run(
        self,
        instance: int = 1,
        function_id: Optional[int] = None,
        function_name: Optional[str] = None,
        **attributes: float,
    ) -> Callback:
        """Creates the callback that records one run.

        Args:
            instance: Instance of the problem.
            function_id: Number of the function in its suite. It is only optional for the
                CEC benchmarks, which define it.
            function_name: Name of the function. Defaults to the name of the `Function`.
            attributes: Numeric attributes of the run, such as `seed=0`. Every run of the
                logger should have the same ones.

        Returns:
            (Callback): Callback to be used in a single `start`.

        """

        for name, value in {"instance": instance, "function_id": function_id}.items():
            if name == "function_id" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise e.TypeError(f"`{name}` should be an integer")
            if value < 0:
                raise e.ValueError(f"`{name}` should be >= 0")

        for name, value in attributes.items():
            if name in _RESERVED_ATTRIBUTES:
                raise e.ValueError(f"`{name}` is a reserved attribute")
            if not np.isscalar(value) or not np.isreal(value) or not np.isfinite(value):
                raise e.TypeError(f"`{name}` should be a finite number")

        names = sorted(attributes)
        if self._attribute_names is None:
            self._attribute_names = names
        elif self._attribute_names != names:
            raise e.ValueError(
                f"every run should have the same attributes: {self._attribute_names}"
            )

        return _IOHRun(self, instance, function_id, function_name, attributes)

    def _create_folder(self) -> Path:
        """Creates a folder that no other logger (or process) is using."""
        self.root.mkdir(parents=True, exist_ok=True)

        suffix = 0
        while True:
            path = self.root / (f"{self.folder}-{suffix}" if suffix else self.folder)
            try:
                path.mkdir()
                return path
            except FileExistsError:
                suffix += 1

    def _write(self, run: "_IOHRun") -> None:
        """Appends a finished run to the data file and updates the metadata file."""
        if self._path is None:
            self._path = self._create_folder()

        name = _file_name(run.function_name)
        key = (run.function_id, name)
        if key not in self._experiments:
            self._experiments[key] = {
                "version": _FORMAT_VERSION,
                "suite": self.suite,
                "function_id": run.function_id,
                "function_name": run.function_name,
                "maximization": False,
                "algorithm": {"name": self.algorithm, "info": self.algorithm_info},
            }
            if self._attribute_names:
                self._experiments[key]["run_attributes"] = self._attribute_names
            self._experiments[key]["attributes"] = ["evaluations", "raw_y"]
            self._experiments[key]["scenarios"] = []

        experiment = self._experiments[key]
        data_file = (
            f"data_f{run.function_id}_{name}/"
            f"IOHprofiler_f{run.function_id}_DIM{run.dimension}.dat"
        )

        for scenario in experiment["scenarios"]:
            if scenario["dimension"] == run.dimension:
                break
        else:
            scenario = {"dimension": run.dimension, "path": data_file, "runs": []}
            experiment["scenarios"].append(scenario)

        data_path = self._path / data_file
        data_path.parent.mkdir(exist_ok=True)
        with open(data_path, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(run.lines()) + "\n")

        scenario["runs"].append(run.summary())

        # The metadata is replaced at once, so it is never left half-written
        path = self._path / f"IOHprofiler_f{run.function_id}_{name}.json"
        temporary = path.with_suffix(".tmp")
        with open(temporary, "w", encoding="utf-8", newline="\n") as f:
            json.dump(experiment, f, indent=2)
        os.replace(temporary, path)


class _IOHRun(Callback):
    """Records the evaluations of a single run (see `IOHLogger.run`)."""

    def __init__(
        self,
        parent: IOHLogger,
        instance: int,
        function_id: Optional[int],
        function_name: Optional[str],
        attributes: Dict[str, float],
    ) -> None:
        super().__init__()

        self.parent = parent
        self.instance = int(instance)
        self.function_id = None if function_id is None else int(function_id)
        self.function_name = function_name
        self.attributes = {k: float(v) for k, v in attributes.items()}

        self.dimension = 0
        self.offset = 0.0
        self.n_evals = 0
        self.best = np.inf
        self.best_position: List[float] = []
        self.rows: List[Tuple[int, float, List[float]]] = []
        self.last: Optional[Tuple[int, float, List[float]]] = None
        self.used = False

    def on_task_begin(self, opt_model: Opytimizer) -> None:
        """Reads the problem information and starts observing the function."""
        if self.used:
            raise e.ValueError("each `start` should receive its own `IOHLogger.run()`")
        if opt_model.space.n_objectives != 1:
            raise e.ValueError("`IOHLogger` only supports single-objective problems")

        function = opt_model.function
        problem = function.pointer

        if self.function_id is None:
            self.function_id = getattr(problem, "_function_id", None)
            if self.function_id is None:
                raise e.ValueError(
                    f"`function_id` should be given to `IOHLogger.run()`, "
                    f"since {function.name} does not define it"
                )
        if self.function_name is None:
            self.function_name = function.name

        if self.parent.relative_to_optimum:
            optimum = getattr(problem, "optimal_value", None)
            if optimum is None:
                raise e.ValueError(
                    f"`relative_to_optimum` needs the `optimal_value` of {function.name}"
                )
            self.offset = float(optimum)

        self.dimension = opt_model.space.n_variables * opt_model.space.n_dimensions
        self.used = True
        function.observers.append(self._observe)

    def on_task_end(self, opt_model: Opytimizer) -> None:
        """Stops observing the function and writes the run."""
        opt_model.function.observers.remove(self._observe)

        if not self.rows:
            logger.warning("Run without finite fitness values: nothing was written.")
            return

        self.parent._write(self)

    def _observe(self, x: Any, fitness: Any, n_calls: int) -> None:
        """Stores the improvements found in a call of the function.

        Args:
            x: Evaluated solution, or batch of solutions.
            fitness: Fitness value(s) of `x`.
            n_calls: Evaluations performed so far, including the ones of this call.

        """

        # A single device -> host copy per call; positions are only copied when stored
        values = _to_host(fitness).astype(np.float64).reshape(-1) - self.offset
        values = np.where(np.isfinite(values), values, np.inf)
        first = n_calls - len(values) + 1

        previous = np.minimum.accumulate(np.concatenate(([self.best], values)))[:-1]
        improved = np.flatnonzero(values < previous)
        store = self.parent.store_positions

        for i in improved:
            position = self._position(x, i, len(values)) if store else []
            self.rows.append((first + int(i), float(values[i]), position))

        if len(improved):
            self.best = float(values[improved[-1]])
            self.best_position = self._position(x, improved[-1], len(values))
        self.n_evals = n_calls

        if self.rows and self.rows[-1][0] == n_calls:
            self.last = None
        else:
            position = self._position(x, -1, len(values)) if store else []
            self.last = (n_calls, float(values[-1]), position)

    @staticmethod
    def _position(x: Any, index: int, n_solutions: int) -> List[float]:
        """Position of a solution as a flat list (empty for trees and graphs)."""
        if not hasattr(x, "ndim"):
            return []
        if x.ndim == 3 or n_solutions > 1:
            x = x[int(index)]

        return _to_host(x).astype(np.float64).reshape(-1).tolist()

    def lines(self) -> List[str]:
        """Lines of the data file: a header, the improvements and the last evaluation."""
        rows = list(self.rows)
        if self.last is not None:
            n_evals, value, position = self.last
            # Infeasible or invalid values are not representable: repeat the best one
            rows.append((n_evals, value if np.isfinite(value) else self.best, position))

        header = ["evaluations", "raw_y"]
        if self.parent.store_positions:
            header += [f"x{i}" for i in range(len(rows[0][2]))]

        lines = [" ".join(header)]
        for n_evals, value, position in rows:
            numbers = (f"{v:.17g}" for v in (value, *position))
            lines.append(" ".join([str(n_evals), *numbers]))

        return lines

    def summary(self) -> Dict[str, Any]:
        """Entry of the run in the metadata file."""
        n_evals, value, _ = self.rows[-1]

        return {
            "instance": self.instance,
            "evals": self.n_evals,
            "best": {"evals": n_evals, "y": value, "x": self.best_position},
            **self.attributes,
        }
