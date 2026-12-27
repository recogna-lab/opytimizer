---
sidebar_position: 20
title: Exporting to IOHprofiler
---

# Exporting to IOHprofiler

Learn how to export runs to the [IOHprofiler](https://iohprofiler.github.io/) data format, which [IOHanalyzer](https://iohanalyzer.liacs.nl) reads to compute runtime profiles, fixed-target and fixed-budget statistics.

## How It Works

An `IOHLogger` holds the data of one algorithm. Each call to `start()` receives its own `logger.run()` callback, which observes every function evaluation, including the ones of the initial population. A row is stored whenever the best value improves, plus the last evaluation of the run.

```text
ioh_data/
  PSO/
    IOHprofiler_f1_CEC2022F1.json        <- metadata and summary of the runs
    data_f1_CEC2022F1/
      IOHprofiler_f1_DIM10.dat           <- evaluations and values of each run
```

* **`function_id`**: Integer that identifies the function. The CEC benchmarks define it; for other functions, use `run(function_id=1)`. The same function should have the same number in every algorithm.
* **`relative_to_optimum`**: Stores $f(x) - f^*$ instead of $f(x)$. It requires a function with an `optimal_value`, as the benchmarks have.
* **`instance`** and **attributes**: `run(instance=1, seed=0)` stores the instance and any numeric attribute of the run.
* **`store_positions`**: Also writes the position of each stored row.

Files are updated when a run ends, so an interrupted run is not stored. An existing folder is never overwritten: a new one is created with a numeric suffix, which also allows parallel processes to share the same `root`.

Only single-objective problems are supported. With tensorized optimizers on the GPU, each batch of fitness values is copied to the host, so avoid the logger when measuring runtime.

## Example Code

```python
import shutil
import time
from pathlib import Path

import numpy as np

from opytimizer import Opytimizer
from opytimizer.benchmarks import CEC2022F1, CEC2022F4
from opytimizer.core import Function, MaxEvaluations
from opytimizer.optimizers.single_objective.evolutionary import DE, LSHADE
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace
from opytimizer.utils.ioh import IOHLogger

# Number of decision variables, evaluations (initial population included) and runs
n_variables = 10
n_evaluations = 5000
n_runs = 5

# Each algorithm is defined by its number of agents and a function that creates it
algorithms = {
    "PSO": (50, lambda: PSO(params={"w": 0.7, "c1": 1.7, "c2": 1.7})),
    "DE": (50, lambda: DE(params={"F": 0.7, "CR": 0.9})),
    "L-SHADE": (18 * n_variables, lambda: LSHADE(MAX_NFE=n_evaluations)),
}
problems = [CEC2022F1(n_variables), CEC2022F4(n_variables)]

# Every execution of this script writes to a new folder
root = Path("ioh_data") / time.strftime("%Y%m%d_%H%M%S")

for name, (n_agents, create_optimizer) in algorithms.items():
    # One logger per algorithm. CEC 2022 functions have a bias, so the error
    # f(x) - f* is stored, which makes logarithmic scales meaningful
    ioh_logger = IOHLogger(root, name, suite="CEC2022", relative_to_optimum=True)

    for problem in problems:
        errors = []

        for seed in range(n_runs):
            np.random.seed(seed)

            space = SearchSpace(
                n_agents, n_variables, 1, problem.lower_bound, problem.upper_bound
            )
            opt = Opytimizer(
                space,
                create_optimizer(),
                Function(problem),
                enable_logging=False,
                show_progress=False,
            )

            # Each `start` receives its own `run`. The CEC benchmarks already know
            # their number; for other functions, use `run(function_id=...)`
            opt.start(
                MaxEvaluations(n_evaluations), callbacks=[ioh_logger.run(seed=seed)]
            )

            best_fit = float(np.asarray(opt.space.best_agent.fit).reshape(-1)[0])
            errors.append(best_fit - problem.optimal_value)

        print(f"{name:8} {problem.name}: median error = {np.median(errors):.4e}")

# The zip file can be uploaded to https://iohanalyzer.liacs.nl
zip_file = shutil.make_archive(str(root), "zip", root)
print(f"Data folder: {root.resolve()}")
print(f"File to upload to IOHanalyzer: {Path(zip_file).resolve()}")
```

Upload the zip file in the IOHanalyzer website to explore the results.
