"""Generates the Pareto fronts shown by the `ParetoFront` component of the website.

Usage (from the `website` folder, with Opytimizer installed):

    python scripts/generate_pareto_fronts.py [problem ...]

Each front is written to `static/fronts/<problem>_<n_objectives>.json` as a list of
points. Without arguments, the fronts of all multi-objective problems are generated.
"""

import json
import sys
from pathlib import Path

from opytimizer import benchmarks
from opytimizer.benchmarks import multi_objective

OUTPUT = Path(__file__).resolve().parents[1] / "static" / "fronts"

# Number of points of the curves (two objectives) and of the surfaces
N_POINTS = {2: 400}
DEFAULT_N_POINTS = 1500


def generate(name: str) -> None:
    """Writes the fronts of a problem, with 2 and 3 objectives if it is scalable."""
    cls = getattr(benchmarks, name)
    if name.startswith(("ZDT", "RE")):
        problems = [cls()]
    else:
        problems = [cls(n_objectives=m) for m in (2, 3)]

    for problem in problems:
        m = problem.n_objectives
        front = problem.pareto_front(N_POINTS.get(m, DEFAULT_N_POINTS))
        points = [[float(f"{value:.5g}") for value in point] for point in front]

        path = OUTPUT / f"{name}_{m}.json"
        path.write_text(json.dumps(points, separators=(",", ":")), encoding="utf-8")
        print(path.name, len(points))


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for problem_name in sys.argv[1:] or multi_objective.__all__:
        generate(problem_name)
