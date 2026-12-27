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

# Number of decision variables, evaluations and runs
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
