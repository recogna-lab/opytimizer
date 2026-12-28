"""Records the optimization tasks animated in the home page of the website.

Each scene comes from a task executed by this script. Usage (from any folder, with
Opytimizer installed):

    python website/scripts/generate_home_animation.py

The recording is written to `website/static/home/animation.json`.
"""

import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from opytimizer import Opytimizer
from opytimizer.benchmarks import DTLZ2, Rastrigin
from opytimizer.core import Function
from opytimizer.core.graph.primitive_set import PrimitiveSet
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.multi_objective.evolutionary import RVEA
from opytimizer.optimizers.single_objective.evolutionary import GP
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace, TreeSpace
from opytimizer.utils.callback import Callback
from opytimizer.utils.reference_vectors import das_dennis

OUTPUT = Path(__file__).resolve().parents[1] / "static" / "home" / "animation.json"


class Recorder(Callback):
    """Stores the positions and the objectives of the agents at every iteration."""

    def __init__(self) -> None:
        self.positions, self.fits = [], []

    def on_iteration_end(self, iteration, opt_model) -> None:
        agents = opt_model.space.agents
        self.positions.append(np.array([np.ravel(a.position) for a in agents]))
        self.fits.append(np.array([np.ravel(a.fit) for a in agents]))


def run(space, optimizer, function, n_iterations, record=True, **kwargs):
    """Runs a task without any output."""
    opt = Opytimizer(
        space,
        optimizer,
        Function(function),
        enable_logging=False,
        show_progress=False,
        **kwargs,
    )
    recorder = Recorder()
    opt.start(MaxIterations(n_iterations), callbacks=[recorder] if record else [])

    return opt, recorder


def swarm(n_iterations: int = 50) -> dict:
    """PSO on the Rastrigin function."""
    np.random.seed(0)
    problem = Rastrigin(n_variables=2)
    space = SearchSpace(40, 2, 1, problem.lower_bound, problem.upper_bound)
    opt, recorder = run(
        space, PSO(params={"w": 0.6, "c1": 1.7, "c2": 1.7}), problem, n_iterations
    )
    print("swarm", np.ravel(opt.space.best_agent.fit))

    return {"frames": np.round(recorder.positions, 3).tolist()}


def front(n_iterations: int = 120, step: int = 2) -> dict:
    """RVEA on DTLZ2 with 3 objectives."""
    np.random.seed(0)
    vectors, n_agents = das_dennis(3, 15)
    problem = DTLZ2(n_objectives=3)
    space = SearchSpace(
        n_agents, problem.n_variables, 3, problem.lower_bound, problem.upper_bound
    )
    optimizer = RVEA(reference_vectors=vectors, max_generations=n_iterations)
    _, recorder = run(space, optimizer, problem, n_iterations)

    # A generation does not keep the order of the previous one. Each solution is paired
    # with the closest one, so that the points move by the shortest path
    # (solutions are repeated in the generations that have less of them)
    size = max(len(fits) for fits in recorder.fits)
    frames = [np.resize(recorder.fits[0], (size, 3))]
    for fits in recorder.fits[step - 1 :: step]:
        fits = np.resize(fits, (size, 3))
        distances = np.linalg.norm(frames[-1][:, None] - fits[None], axis=2)
        frames.append(fits[linear_sum_assignment(distances)[1]])
    print("front", np.abs(np.linalg.norm(frames[-1], axis=1) - 1).max())

    return {"step": step, "frames": np.round(frames, 3).tolist()}


def formula(n_iterations: int = 120) -> dict:
    """Genetic Programming on a symbolic regression."""

    class Array:
        """Type of the nodes."""

    x = np.linspace(-6, 6, 121)
    target = np.sin(x) * x + x
    best = None

    # Among a few runs, shows the one with the largest number of improvements
    # whose formulas fit in the screen
    for seed in range(24):
        np.random.seed(seed)
        random.seed(seed)

        pset = PrimitiveSet(name="Regression", root_type=Array)
        pset.add_primitive(np.sin, (Array,), Array, name="sin")
        pset.add_primitive(np.add, (Array, Array), Array, name="add")
        pset.add_primitive(np.multiply, (Array, Array), Array, name="mul")
        pset.add_terminal(value=x, output_type=Array, name="x")
        pset.validate()

        def error(tree):
            # Among trees with similar errors, prefers the smallest
            return np.mean(np.abs(tree.evaluate() - target)) + 0.02 * len(tree.nodes)

        space = TreeSpace(60, 1, pset, min_depth=1, max_depth=4)
        opt, _ = run(
            space, GP(), error, n_iterations, record=False, save_history=True
        )

        steps = []
        for iteration, (tree, _) in enumerate(opt.history.best_agent):
            text = infix(tree.root)
            if not steps or steps[-1]["formula"] != text:
                y = np.broadcast_to(tree.evaluate(), x.shape)
                steps.append(
                    {
                        "iteration": iteration + 1,
                        "formula": text,
                        "error": round(float(np.mean(np.abs(y - target))), 3),
                        "y": np.round(y, 2).tolist(),
                    }
                )
        solved = steps[-1]["error"] < 1e-6
        solved = solved and all(len(step["formula"]) <= 40 for step in steps)
        if solved and (best is None or len(steps) > len(best)):
            best = steps
        print("formula", seed, solved, ascii([s["formula"] for s in steps]))

    return {
        "x": np.round(x, 2).tolist(),
        "y": np.round(target, 2).tolist(),
        "steps": best,
    }


def infix(node) -> str:
    """Expression of a tree in the usual notation."""
    if node.is_terminal:
        return node.name

    args = [infix(child) for child in node.children]
    if node.name == "sin":
        return f"sin({args[0]})"

    if node.name == "add":
        return " + ".join(args)

    return " · ".join(
        f"({arg})" if child.name == "add" else arg
        for arg, child in zip(args, node.children)
    )


if __name__ == "__main__":
    scenes = {"swarm": swarm(), "front": front(), "formula": formula()}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(scenes, separators=(",", ":")), encoding="utf-8")
