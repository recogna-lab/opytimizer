import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection

import opytimizer.utils.exception as e
from opytimizer import Opytimizer
from opytimizer.benchmarks import DTLZ2
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2
from opytimizer.spaces import SearchSpace
from opytimizer.visualization import (
    plot_agents,
    plot_pareto_front_comparison,
    plot_pareto_front_evolution,
)

PLOTS = {
    "agents": lambda fronts, **kwargs: plot_agents(fronts[0], **kwargs),
    "comparison": lambda fronts, **kwargs: plot_pareto_front_comparison(
        *fronts, **kwargs
    ),
    "evolution": lambda fronts, **kwargs: plot_pareto_front_evolution(fronts, **kwargs),
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _fronts(n_objectives, n_fronts=2, n_points=12):
    rng = np.random.default_rng(0)
    scale = 10.0 ** np.arange(n_objectives)

    return [rng.random((n_points, n_objectives)) * scale for _ in range(n_fronts)]


def _bundles(ax):
    # The last collection has the vertical axes
    return [c for c in ax.collections if isinstance(c, LineCollection)][:-1]


@pytest.mark.parametrize("name", PLOTS)
@pytest.mark.parametrize("n_objectives", [4, 5, 10, 15])
def test_matplotlib_parallel_coordinates(name, n_objectives):
    fronts = _fronts(n_objectives)
    figure = PLOTS[name](fronts, title="Title").figure

    (ax,) = figure.axes
    bundles = _bundles(ax)
    assert len(bundles) == (1 if name == "agents" else 2)
    assert ax.get_title() == "Title"
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        f"Obj {i + 1}" for i in range(n_objectives)
    ]

    # One line per solution, normalized by the range of all the fronts together
    values = np.concatenate(fronts[: len(bundles)])
    low, high = values.min(axis=0), values.max(axis=0)
    for front, bundle in zip(fronts, bundles):
        lines = np.array(bundle.get_segments())
        assert lines.shape == (len(front), n_objectives, 2)
        np.testing.assert_allclose(lines[0, :, 0], np.arange(n_objectives))
        np.testing.assert_allclose(lines[:, :, 1], (front - low) / (high - low))

    # The ends of each axis show the original values
    texts = {text.get_text() for text in ax.texts}
    assert {f"{v:.3g}" for v in np.concatenate((low, high))} == texts


@pytest.mark.parametrize("name", PLOTS)
def test_matplotlib_shared_scale(name):
    fronts = _fronts(4)
    (ax,) = PLOTS[name](fronts, normalize=False).figure.axes

    lines = np.array(_bundles(ax)[0].get_segments())
    np.testing.assert_allclose(lines[:, :, 1], fronts[0])
    assert ax.get_ylim()[1] >= max(f.max() for f in fronts[: len(_bundles(ax))])


def test_plotly_agents():
    (front,) = _fronts(5, 1)
    figure = plot_agents(front, backend="plotly", title="Title").figure

    (trace,) = figure.data
    assert trace.type == "parcoords"
    assert figure.layout.title.text == "Title"
    assert [d.label for d in trace.dimensions] == [f"Obj {i + 1}" for i in range(5)]
    for i, dimension in enumerate(trace.dimensions):
        np.testing.assert_allclose(dimension["values"], front[:, i])
        np.testing.assert_allclose(
            dimension.range, (front[:, i].min(), front[:, i].max())
        )


@pytest.mark.parametrize("name", ["comparison", "evolution"])
def test_plotly_groups(name):
    fronts = _fronts(5)
    figure = PLOTS[name](fronts, backend="plotly").figure

    assert len(figure.data) == 2
    for front, trace in zip(fronts, figure.data):
        # Solutions are separated by gaps, and hovering shows the original values
        values = np.asarray(trace.customdata, dtype=float).reshape(len(front), 6)
        np.testing.assert_allclose(values[:, :5], front)
        assert np.all(np.isnan(values[:, 5]))
        assert np.nanmax(trace.y) <= 1.0 and np.nanmin(trace.y) >= 0.0


def test_names_and_labels():
    fronts = _fronts(4)
    labels = ["Cost", "Mass", "Drag", "Noise"]

    (ax,) = plot_pareto_front_comparison(
        *fronts, labels=["A", "B"], obj_labels=labels
    ).figure.axes
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A", "B"]
    assert [t.get_text() for t in ax.get_xticklabels()] == labels

    (ax,) = plot_pareto_front_evolution(fronts * 3, iterations=[1, 6]).figure.axes
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Iter 1", "Iter 6"]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("name", PLOTS)
def test_degenerate_values(name, backend):
    # A constant objective, a single solution and an infeasible (infinite) one
    fronts = [np.array([[1.0, 2.0, 0.0, 3.0]]), np.array([[2.0, 2.0, np.inf, 5.0]])]
    PLOTS[name](fronts, backend=backend)


@pytest.mark.parametrize("name", PLOTS)
def test_invalid_objectives(name):
    with pytest.raises(e.ValueError):
        PLOTS[name](_fronts(1))

    if name != "agents":
        with pytest.raises(e.ValueError):
            PLOTS[name]([_fronts(4)[0], _fronts(5)[0]])


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("name", PLOTS)
@pytest.mark.parametrize("n_objectives", [2, 3])
def test_scatter_plots_are_kept(name, n_objectives, backend):
    figure = PLOTS[name](_fronts(n_objectives), backend=backend).figure

    if backend == "matplotlib":
        (ax,) = figure.axes
        assert ax.name == ("3d" if n_objectives == 3 else "rectilinear")
        assert not any(isinstance(c, LineCollection) for c in ax.collections)
    else:
        layout = figure.layout.scene if n_objectives == 3 else figure.layout
        assert figure.layout.title.text
        assert layout.xaxis.title.text == "Obj 1"
        assert layout.yaxis.title.text == "Obj 2"
        kind = "scatter3d" if n_objectives == 3 else "scatter"
        assert all(trace.type == kind for trace in figure.data)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_optimization_task(backend, tmp_path):
    problem = DTLZ2(n_objectives=5)
    space = SearchSpace(
        20,
        problem.n_variables,
        problem.n_objectives,
        problem.lower_bound,
        problem.upper_bound,
    )
    opt = Opytimizer(space, NSGA2(), Function(problem), save_history=True)
    opt.start(MaxIterations(3))

    path = tmp_path / ("plot.png" if backend == "matplotlib" else "plot.html")
    plot_agents(opt.space.pareto_front, backend=backend).save(str(path))
    assert path.stat().st_size > 0

    plot_agents(opt.space.agents, backend=backend)
    plot_pareto_front_evolution(opt.history.pareto_front, backend=backend)
    plot_pareto_front_comparison(
        opt.space.pareto_front, opt.space.agents, backend=backend
    )
