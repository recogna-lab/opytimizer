"""Generates the animation and the gallery shown in the README and in the website.

Every image comes from an optimization task executed by this script. Usage (from any
folder, with Opytimizer installed):

    python website/scripts/generate_showcase.py [hero convergence front many tree]

The images are written to the `assets` folder of the repository.
"""

import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from opytimizer import Opytimizer
from opytimizer.benchmarks import CEC2022F4, DTLZ2, DTLZ7, Rastrigin
from opytimizer.core import Function
from opytimizer.core.graph.primitive_set import PrimitiveSet
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2, RVEA
from opytimizer.optimizers.single_objective.evolutionary import CMAES, DE, GP
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace, TreeSpace
from opytimizer.utils.callback import Callback
from opytimizer.utils.reference_vectors import das_dennis
from opytimizer.visualization import (
    plot_agents,
    plot_convergence,
    plot_graph,
    plot_pareto_front_comparison,
)

OUTPUT = Path(__file__).resolve().parents[2] / "assets"

BACKGROUND = "#14132e"
INK = "#e8e8f5"
ACCENT = "#ffb545"


class Recorder(Callback):
    """Stores the positions and the objectives of the agents at every iteration."""

    def __init__(self) -> None:
        self.positions, self.fits = [], []

    def on_iteration_end(self, iteration, opt_model) -> None:
        agents = opt_model.space.agents
        self.positions.append(np.array([np.ravel(a.position) for a in agents]))
        self.fits.append(np.array([np.ravel(a.fit) for a in agents]))


def run(problem, optimizer, n_agents, n_iterations, callbacks=None):
    """Runs an optimizer over a built-in benchmark."""
    np.random.seed(0)
    space = SearchSpace(
        n_agents,
        problem.n_variables,
        problem.n_objectives if hasattr(problem, "n_objectives") else 1,
        problem.lower_bound,
        problem.upper_bound,
    )
    opt = Opytimizer(
        space,
        optimizer,
        Function(problem),
        save_history=True,
        enable_logging=False,
        show_progress=False,
    )
    opt.start(MaxIterations(n_iterations), callbacks=callbacks or [])

    return opt


def hero() -> None:
    """Swarm on Rastrigin's function next to a front converging to the unit sphere."""
    n_frames = 60

    swarm, front = Recorder(), Recorder()
    rastrigin = Rastrigin(n_variables=2)
    run(rastrigin, PSO(params={"w": 0.6, "c1": 1.7, "c2": 1.7}), 40, n_frames, [swarm])

    vectors, n_agents = das_dennis(3, 13)
    dtlz2 = DTLZ2(n_objectives=3)
    rvea = RVEA(reference_vectors=vectors, max_generations=n_frames)
    run(dtlz2, rvea, n_agents, n_frames, [front])

    fig = plt.figure(figsize=(9.6, 4.5), facecolor=BACKGROUND)
    left = fig.add_axes((0.04, 0.11, 0.42, 0.78))
    right = fig.add_axes((0.51, 0.06, 0.46, 0.88), projection="3d")

    generation = fig.text(0.5, 0.03, "", color=INK, fontsize=12, ha="center")

    grid = np.linspace(-5.12, 5.12, 200)
    X, Y = np.meshgrid(grid, grid)
    Z = rastrigin(np.stack((X.ravel(), Y.ravel()), axis=1)).reshape(X.shape)

    landscape = LinearSegmentedColormap.from_list(
        "landscape", ["#0d0c22", "#2b2a72", "#5a55c8", "#a9a4f0"]
    )

    def draw(frame):
        # The last frames hold the result while the front rotates
        i = min(frame, n_frames - 1)

        left.clear()
        left.imshow(Z, extent=(-5.12, 5.12) * 2, origin="lower", cmap=landscape)
        left.scatter(*swarm.positions[i].T, s=34, c=ACCENT, edgecolors="black", lw=0.6)
        left.set(xlim=(-5.12, 5.12), ylim=(-5.12, 5.12), xticks=[], yticks=[])
        left.set_title("PSO on Rastrigin", color=INK, fontsize=13)

        right.clear()
        right.set_facecolor(BACKGROUND)
        # Solutions outside the axes are not drawn
        F = front.fits[i][np.all(front.fits[i] <= 1.6, axis=1)]
        right.scatter(*F.T, s=16, c=F[:, 2], cmap="cool", vmin=0, vmax=1.1, alpha=1)
        right.set(xlim=(0, 1.6), ylim=(0, 1.6), zlim=(0, 1.6))
        right.view_init(elev=24, azim=25 + 0.55 * frame)
        for axis in (right.xaxis, right.yaxis, right.zaxis):
            axis.set_pane_color((1, 1, 1, 0.04))
            axis.line.set_color("#55547a")
            axis._axinfo["grid"]["color"] = "#2e2d55"
            axis.set_ticklabels([])
        right.set_title(
            "RVEA on DTLZ2 (3 objectives)", color=INK, fontsize=13, y=0.95, pad=0
        )
        generation.set_text(f"Generation {i + 1}")

    fig.set_dpi(90)
    frames = []
    for frame in range(n_frames + 24):
        draw(frame)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))

    # All frames share the same colors, taken from the first and the last ones
    ends = np.concatenate((np.asarray(frames[0]), np.asarray(frames[-1])))
    palette = Image.fromarray(ends).quantize(256)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        OUTPUT / "showcase.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )


def convergence() -> None:
    """Convergence of three optimizers on a CEC 2022 function."""
    problem = CEC2022F4(10)
    optimizers = [PSO(), DE(params={"F": 0.5, "CR": 0.9}), CMAES()]
    histories = [run(problem, o, 50, 300).history.best_agent for o in optimizers]

    plot_convergence(
        *histories, labels=["PSO", "DE", "CMA-ES"], title="Convergence: CEC 2022 F4"
    ).save(str(OUTPUT / "gallery_convergence.png"), dpi=110)


def front() -> None:
    """Three-objective front."""
    opt = run(DTLZ7(n_objectives=3), NSGA2(), 300, 250)

    plot = plot_agents(
        opt.space.pareto_front, title="NSGA-II: DTLZ7 (3 objectives)", color="#257de0"
    )
    plot.figure.set_size_inches(8, 5)
    plot.figure.axes[0].set_box_aspect(None, zoom=0.9)
    # Keeps the margins, so that the image has the proportions of the other ones
    plot.figure.savefig(OUTPUT / "gallery_front.png", dpi=110)


def many() -> None:
    """Many-objective fronts in parallel coordinates."""
    problem = DTLZ2(n_objectives=6)
    vectors, n_agents = das_dennis(6, 4)
    fronts = [
        run(problem, optimizer, n_agents, 150).space.pareto_front
        for optimizer in (NSGA2(), RVEA(reference_vectors=vectors, max_generations=150))
    ]

    plot_pareto_front_comparison(
        *fronts, labels=["NSGA-II", "RVEA"], title="DTLZ2 (6 objectives)"
    ).save(str(OUTPUT / "gallery_many.png"), dpi=110)


def tree() -> None:
    """Symbolic regression with Genetic Programming."""

    class Array:
        """Type of the nodes."""

    np.random.seed(3)
    random.seed(3)
    x = np.linspace(-3, 3, 100)
    target = np.sin(x) * x + x

    pset = PrimitiveSet(name="Regression", root_type=Array)
    pset.add_primitive(np.sin, (Array,), Array, name="sin")
    pset.add_primitive(np.add, (Array, Array), Array, name="+")
    pset.add_primitive(np.multiply, (Array, Array), Array, name="*")
    pset.add_terminal(value=x, output_type=Array, name="x")
    pset.validate()

    def error(individual):
        return np.mean(np.abs(individual.evaluate() - target)) + 0.01 * individual.depth

    space = TreeSpace(
        n_agents=60,
        n_objectives=1,
        pset=pset,
        min_depth=2,
        max_depth=4,
        method="half_and_half",
    )
    opt = Opytimizer(
        space, GP(), Function(error), enable_logging=False, show_progress=False
    )
    opt.start(MaxIterations(100))
    print("tree error", opt.space.best_agent.fit, opt.space.best_agent.position)

    plot_graph(
        opt.space.best_agent.position, title="Genetic Programming: x sin(x) + x"
    ).save(str(OUTPUT / "gallery_tree.png"), dpi=110)


if __name__ == "__main__":
    IMAGES = (hero, convergence, front, many, tree)
    names = sys.argv[1:] or [image.__name__ for image in IMAGES]
    for image in IMAGES:
        if image.__name__ in names:
            image()
