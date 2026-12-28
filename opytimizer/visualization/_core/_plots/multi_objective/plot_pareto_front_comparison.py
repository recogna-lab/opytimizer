from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core import Agent
from opytimizer.visualization._core import fields as F
from opytimizer.visualization._core._plots.multi_objective import _parallel
from opytimizer.visualization._core.transfer import batch_agents_to_matrices, to_numpy


def extract_data(
    result=None,
    *args: Union[List[Agent], Tuple[Any, Any], Any],
    fields: Optional[Iterable[str]] = None,
    **kwargs,
) -> Dict:
    if not args:
        raise e.ValueError("No Pareto fronts provided for comparison.")

    fmap = F.resolve(fields)
    out: Dict = {}
    colors = plt.colormaps.get_cmap("tab10")(np.linspace(0, 1, len(args)))

    need_matrix = F.wants_any(fmap, "fronts", "n_obj", "obj_labels")
    if need_matrix:

        matrices = []
        for arg in args:
            # Case 1: Agent list
            if isinstance(arg, list) and len(arg) > 0 and isinstance(arg[0], Agent):
                matrices.append(batch_agents_to_matrices([arg])[0])

            # Case 2: Tuple
            elif isinstance(arg, tuple) and len(arg) == 2:
                matrices.append(to_numpy(arg[1]))

            # Case 3: n-dimensional array
            else:
                matrices.append(to_numpy(arg))

        for idx, matrix in enumerate(matrices):
            if matrix.ndim != 2:
                raise e.ValueError(
                    f"Front at index {idx} must be 2D with shape (N, M), got shape {matrix.shape}."
                )

        n_obj = _parallel.validate_objectives(matrices)

        if F.wants(fmap, "fronts"):
            out["fronts"] = matrices
        if F.wants(fmap, "n_obj"):
            out["n_obj"] = n_obj
        if F.wants(fmap, "obj_labels"):
            out["obj_labels"] = kwargs.get("obj_labels") or [
                f"Obj {i+1}" for i in range(n_obj)
            ]

        if n_obj > _parallel.MAX_SCATTER_OBJECTIVES:
            out["figsize"] = _parallel.figure_size(n_obj)
            # Crossing lines require neighboring colors with a high contrast
            colors = plt.colormaps.get_cmap("tab10")(np.arange(len(args)) % 10)

    if F.wants(fmap, "normalize"):
        out["normalize"] = kwargs.get("normalize", True)
    if F.wants(fmap, "title"):
        out["title"] = kwargs.get("title") or "Pareto Front Comparison"
    if F.wants(fmap, "alg_labels"):
        out["alg_labels"] = kwargs.get("labels") or [
            f"Algorithm {i+1}" for i in range(len(args))
        ]
    if F.wants(fmap, "colors"):
        out["colors"] = colors

    return out


def draw_mpl(ax, data: Dict) -> None:
    n_obj = data["n_obj"]

    if n_obj > _parallel.MAX_SCATTER_OBJECTIVES:
        _parallel.draw_mpl(
            ax,
            data["fronts"],
            data["colors"],
            data,
            data["obj_labels"],
            names=data["alg_labels"],
        )
        return

    if n_obj == 3 and ax.name != "3d":
        fig = ax.get_figure()
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")

    for fit, name, color in zip(data["fronts"], data["alg_labels"], data["colors"]):
        if n_obj == 2:
            idx = np.argsort(fit[:, 0])
            ax.plot(fit[idx, 0], fit[idx, 1], "-", color=color, alpha=0.4)
            ax.scatter(
                fit[:, 0],
                fit[:, 1],
                color=color,
                label=name,
                edgecolors="k",
                s=35,
            )
        else:
            ax.scatter(
                fit[:, 0],
                fit[:, 1],
                fit[:, 2],
                color=color,
                label=name,
                s=30,
            )
            ax.set_zlabel(data["obj_labels"][2])

    ax.set_title(data["title"])
    ax.set_xlabel(data["obj_labels"][0])
    ax.set_ylabel(data["obj_labels"][1])
    ax.legend()


def draw_ply(fig, data: Dict) -> None:
    import matplotlib.colors as mcolors
    import plotly.graph_objects as go

    if data["n_obj"] > _parallel.MAX_SCATTER_OBJECTIVES:
        _parallel.draw_groups_ply(
            fig,
            data["fronts"],
            [mcolors.to_hex(color) for color in data["colors"]],
            data,
            data["obj_labels"],
            data["alg_labels"],
        )
        return

    for fit, name, color in zip(data["fronts"], data["alg_labels"], data["colors"]):
        color_hex = mcolors.to_hex(color)
        if data["n_obj"] == 2:
            idx = np.argsort(fit[:, 0])
            fig.add_trace(
                go.Scatter(
                    x=fit[idx, 0],
                    y=fit[idx, 1],
                    mode="lines+markers",
                    name=name,
                    marker=dict(color=color_hex),
                )
            )
        else:
            fig.add_trace(
                go.Scatter3d(
                    x=fit[:, 0],
                    y=fit[:, 1],
                    z=fit[:, 2],
                    mode="markers",
                    name=name,
                    marker=dict(color=color_hex),
                )
            )

    axes = dict(
        xaxis_title=data["obj_labels"][0],
        yaxis_title=data["obj_labels"][1],
    )
    if data["n_obj"] == 3:
        axes = dict(scene=dict(axes, zaxis_title=data["obj_labels"][2]))
    fig.update_layout(title=data["title"], **axes)
