"""Parallel coordinates shared by the plots of many-objective (M > 3) populations.

Each objective is a vertical axis and each solution is a line that crosses them.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import opytimizer.utils.exception as e

# Populations with more objectives than this are drawn with parallel coordinates
MAX_SCATTER_OBJECTIVES = 3


def validate_objectives(matrices: Sequence[np.ndarray]) -> int:
    """Number of objectives shared by all matrices of shape (N, M).

    Args:
        matrices: Fitness matrices to be drawn in the same plot.

    Returns:
        (int): Number of objectives.

    """

    n_objectives = sorted({matrix.shape[1] for matrix in matrices})

    if len(n_objectives) > 1:
        raise e.ValueError(
            "All fronts should have the same number of objectives, "
            f"got {n_objectives}."
        )
    if n_objectives[0] < 2:
        raise e.ValueError("This plot requires at least 2 objectives.")

    return n_objectives[0]


def figure_size(n_objectives: int) -> Tuple[float, float]:
    """Matplotlib figure size, which grows with the number of axes."""
    return max(8.0, 0.9 * n_objectives), 5.0


def _limits(
    matrices: Sequence[np.ndarray], normalize: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper limits of each axis, ignoring non-finite values."""
    values = np.concatenate(matrices, axis=0).astype(float)
    values = np.where(np.isfinite(values), values, np.nan)

    if np.any(np.all(np.isnan(values), axis=0)):
        raise e.ValueError("Every objective requires at least one finite value.")

    low, high = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
    if not normalize:
        low, high = np.full_like(low, low.min()), np.full_like(high, high.max())

    # Constant objectives lie at the middle of their axis
    flat = high <= low
    margin = np.where(flat, np.maximum(0.5 * np.abs(low), 0.5), 0.0)

    return low - margin, high + margin


def _opacity(n_lines: int) -> float:
    """Opacity of the lines, which decreases as the plot gets crowded."""
    return float(np.clip(40.0 / max(1, n_lines), 0.15, 0.8))


def draw_mpl(
    ax,
    matrices: Sequence[np.ndarray],
    colors: Sequence,
    data: Dict,
    axis_labels: List[str],
    names: Optional[Sequence[str]] = None,
    legend_title: Optional[str] = None,
) -> None:
    """Draws one bundle of lines per matrix, using Matplotlib.

    Args:
        ax: Two-dimensional axes.
        matrices: Fitness matrices of shape (N, M).
        colors: Color of each matrix.
        data: Data of the plot, with its `title` and `normalize`.
        axis_labels: Names of the objectives.
        names: Names of the matrices, shown in the legend (None hides it).
        legend_title: Title of the legend.

    """

    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    normalize = data.get("normalize", True)
    low, high = _limits(matrices, normalize)
    x = np.arange(len(low))

    for order, (matrix, color) in enumerate(zip(matrices, colors)):
        y = (matrix - low) / (high - low) if normalize else matrix
        lines = np.stack((np.broadcast_to(x, y.shape), y), axis=2)
        ax.add_collection(
            LineCollection(
                lines,
                colors=[color],
                alpha=_opacity(len(matrix)),
                linewidths=1.2,
                zorder=2 + order / len(matrices),
            )
        )

    ends = (0.0, 1.0) if normalize else (low[0], high[0])
    ax.vlines(x, *ends, color="black", linewidth=0.8, zorder=3)

    ax.set_xlim(-0.3, x[-1] + 0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(axis_labels)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)

    if normalize:
        # Each axis has its own scale, given by the values at its ends
        ax.set_ylim(-0.08, 1.08)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        style = {"ha": "center", "fontsize": "small"}
        for position in x:
            ax.text(position, 1.02, f"{high[position]:.3g}", va="bottom", **style)
            ax.text(position, -0.02, f"{low[position]:.3g}", va="top", **style)
    else:
        margin = 0.04 * (high[0] - low[0])
        ax.set_ylim(low[0] - margin, high[0] + margin)
        ax.set_ylabel("Objective value")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

    ax.set_title(data["title"])
    if names is not None:
        ax.legend(
            [Line2D([], [], color=color, linewidth=2) for color in colors],
            names,
            title=legend_title,
            fontsize="small",
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            frameon=False,
        )


def draw_ply(fig, matrix: np.ndarray, color, data: Dict, axis_labels: List[str]):
    """Draws a single population, whose axes can be brushed and reordered, in Plotly.

    Args:
        fig: Plotly figure.
        matrix: Fitness matrix of shape (N, M).
        color: Color of the lines.
        data: Data of the plot, with its `title` and `normalize`.
        axis_labels: Names of the objectives.

    """

    import plotly.graph_objects as go

    low, high = _limits([matrix], data.get("normalize", True))

    fig.add_trace(
        go.Parcoords(
            line=dict(color=color),
            dimensions=[
                dict(label=label, values=matrix[:, i], range=[low[i], high[i]])
                for i, label in enumerate(axis_labels)
            ],
        )
    )
    # The labels of the axes are drawn above them
    fig.update_layout(title=data["title"], margin=dict(t=120))


def draw_groups_ply(
    fig,
    matrices: Sequence[np.ndarray],
    colors: Sequence[str],
    data: Dict,
    axis_labels: List[str],
    names: Sequence[str],
    legend_title: Optional[str] = None,
) -> None:
    """Draws one trace per matrix, which can be hidden from the legend, in Plotly.

    Args:
        fig: Plotly figure.
        matrices: Fitness matrices of shape (N, M).
        colors: Color of each matrix.
        data: Data of the plot, with its `title` and `normalize`.
        axis_labels: Names of the objectives.
        names: Names of the matrices, shown in the legend.
        legend_title: Title of the legend.

    """

    import plotly.graph_objects as go

    normalize = data.get("normalize", True)
    low, high = _limits(matrices, normalize)
    n_objectives = len(low)

    for matrix, color, name in zip(matrices, colors, names):
        y = (matrix - low) / (high - low) if normalize else matrix

        # A gap (NaN) after each solution splits the trace into separate lines
        gap = np.full((len(matrix), 1), np.nan)
        fig.add_trace(
            go.Scatter(
                x=np.tile(np.append(np.arange(n_objectives), np.nan), len(matrix)),
                y=np.concatenate((y, gap), axis=1).ravel(),
                customdata=np.concatenate((matrix, gap), axis=1).ravel(),
                mode="lines",
                name=name,
                line=dict(color=color, width=1.2),
                opacity=_opacity(len(matrix)),
                hovertemplate="%{x}: %{customdata:.4g}",
            )
        )

    ticks = [
        f"{label}<br>[{a:.3g}, {b:.3g}]" if normalize else label
        for label, a, b in zip(axis_labels, low, high)
    ]
    fig.update_layout(
        title=data["title"],
        legend_title=legend_title,
        xaxis=dict(
            tickmode="array", tickvals=list(range(n_objectives)), ticktext=ticks
        ),
        yaxis_title=f"{'Normalized objective' if normalize else 'Objective'} value",
    )
