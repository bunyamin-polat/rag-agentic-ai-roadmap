"""One look for every chart in the notebooks and READMEs.

Call `use_style()` once at the top of a notebook. After that, plain Matplotlib code draws sharp
charts with the roadmap's colors and fonts:

    from roadmap.style import BLUE, title, use_style

    use_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values, color=BLUE)
    title(ax, "What the chart shows", "how to read it")

The color order was tested for color-blind readers: neighbors in `SERIES` stay easy to tell
apart. Use the colors in this order, and keep one color for one thing in the whole notebook.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# The colors for data, in the order in which a chart should use them.
BLUE, ORANGE, TEAL, YELLOW = "#257DE0", "#F47230", "#00B894", "#F2A600"
PINK, GREEN, VIOLET, RED = "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647"
SERIES = (BLUE, ORANGE, TEAL, YELLOW, PINK, GREEN, VIOLET, RED)

# The colors for everything that is not data.
INK, MUTED, GRID, GRAY = "#152238", "#64748B", "#E2E8F0", "#CBD5E1"

# From light to dark in one color, for heatmaps: darker always means more.
BLUES = LinearSegmentedColormap.from_list(
    "roadmap_blues", ["#F5F9FF", "#CCE3FD", "#84B9F3", "#338CED", "#1757AC", "#0E3D7E"]
)

SCREEN_DPI = 110  # notebooks show twice as many pixels, so text stays sharp on every screen
FILE_DPI = 220  # for images that the READMEs show
FONTS = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")


def _installed_fonts() -> list[str]:
    """Return the fonts of `FONTS` that this computer has, in the same order."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return [name for name in FONTS if name in installed]


def use_style() -> None:
    """Set the roadmap's chart style for all charts that follow."""
    mpl.rcParams.update(
        {
            "figure.dpi": SCREEN_DPI,
            "savefig.dpi": FILE_DPI,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": _installed_fonts(),  # the next font fills in a sign, such as an arrow
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2.2,
            "lines.markersize": 8,
            "lines.markeredgecolor": "white",
            "lines.markeredgewidth": 1.4,
            "legend.frameon": False,
        }
    )
    try:
        from IPython.core.getipython import get_ipython
        from matplotlib_inline.backend_inline import set_matplotlib_formats
    except ImportError:  # a plain script without Jupyter
        return
    if get_ipython() is not None:
        set_matplotlib_formats("retina")  # twice the pixels at the same size


def title(ax: Axes, text: str, subtitle: str = "") -> None:
    """Write a bold title over a chart, and a gray line under it that says how to read it."""
    ax.set_title(text, pad=27 if subtitle else 12)
    if subtitle:
        ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 9),
            textcoords="offset points",
            fontsize=10,
            color=MUTED,
        )


def bar_labels(ax: Axes, labels: str | Sequence[str] = "{:g}", **kwargs) -> None:
    """Write a value at the end of each bar. `labels` is a format such as "{:.0%}", or texts."""
    for number, bars in enumerate(ax.containers):
        if isinstance(labels, str):
            ax.bar_label(bars, fmt=labels, padding=4, fontsize=10, color=INK, **kwargs)
        elif number == 0:
            ax.bar_label(bars, labels=labels, padding=4, fontsize=10, color=INK, **kwargs)


def heatmap(
    ax: Axes,
    values: np.ndarray,
    labels: Sequence[str],
    low: float,
    high: float,
    dark_is_low: bool = False,
) -> None:
    """Draw a square table of numbers. Darker cells are closer pairs.

    `low` and `high` are the values of the lightest and the darkest cell. For distances, where a
    small number means close, set `dark_is_low=True`.
    """
    colors = BLUES.reversed() if dark_is_low else BLUES
    ax.imshow(values, cmap=colors, vmin=low, vmax=high)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    # White lines between the cells
    edges = np.arange(len(labels) + 1) - 0.5
    ax.hlines(edges, -0.5, len(labels) - 0.5, color="white", linewidth=2)
    ax.vlines(edges, -0.5, len(labels) - 0.5, color="white", linewidth=2)
    for row, col in np.ndindex(values.shape):
        share = (values[row, col] - low) / (high - low)
        dark = share < 0.45 if dark_is_low else share > 0.55
        ax.text(
            col,
            row,
            f"{values[row, col]:.2f}",
            ha="center",
            va="center",
            fontsize=9.5,
            color="white" if dark else INK,
        )


def save(fig: Figure, path: str | Path) -> None:
    """Save a chart as a sharp PNG file for a README."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FILE_DPI, bbox_inches="tight", pad_inches=0.15)
