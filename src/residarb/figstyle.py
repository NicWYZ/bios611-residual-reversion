"""Shared figure style and the JSON file where each figure's numbers go."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

__all__ = [
    "DIVERGING",
    "GRID",
    "MUTED",
    "SERIES",
    "TEXT",
    "TEXT_SECONDARY",
    "apply",
    "save",
    "write_results",
]

SERIES: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
MUTED = "#9c9c9c"

DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#dc3c3d"]
)


def apply() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "text.color": TEXT,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "axes.prop_cycle": plt.cycler(color=list(SERIES)),
        }
    )


def save(fig: plt.Figure, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return value


def write_results(name: str, numbers: dict[str, Any], directory: str | Path = "results") -> Path:
    """Write the numbers a figure shows to ``<directory>/<name>.json``."""
    path = Path(directory) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(numbers), indent=2, sort_keys=True) + "\n")
    return path
