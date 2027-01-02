"""One style for every paper figure: size, fonts, axes, and a fixed colour per method.

Wrap each figure function in `@paper_style` so its figure is built and saved under `RC`:

    @paper_style
    def figure9(pm, version):
        fig, axes = plt.subplots(1, 4, figsize=size(0.3))
        ...
        save_figure(fig, version, "fig9_init_control_pairs.pdf")

Figures are drawn at the TMLR text width (`TEXT_WIDTH`), so at `width=\\textwidth` fonts print at
their nominal size (8 pt labels, 7 pt ticks) and every figure has the same type size.

Colours follow the method, never its position in a plot (the Okabe-Ito palette, which stays
apart under the common colour-vision deficiencies): GBPR's starts are blue (compiled), orange
(rescaled), green (Xavier) and purple (mixed); the symbolic baselines are vermillion (GP) and
dark grey (BFS). Neutral greys carry everything that is not a method (before repair, ties,
reference lines).
"""

from __future__ import annotations

import functools

import matplotlib as mpl
from cycler import cycler

TEXT_WIDTH = 6.5  # inches: the TMLR text width

TEXT = "#191919"  # primary text ink
MUTED = "#666666"  # secondary text: reference labels, annotations
AXIS = "#999999"  # spines and ticks
GRID = "#e6e6e6"
NEUTRAL = "#a6a6a6"  # non-method marks: before repair, ties, reference lines

#: One colour per method, the same in every figure.
METHOD_COLORS = {
    "compiled": "#0072B2",  # blue
    "rescaled": "#E69F00",  # orange
    "xavier": "#009E73",  # green
    "mixed": "#CC79A7",  # purple: the mixed starts of the initialization sweep
    "GP": "#D55E00",  # vermillion
    "BFS": "#4D4D4D",  # dark grey
}
#: Fallback order for series that are not methods (e.g. init-pilot arms).
CYCLE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#4D4D4D", "#F0E442"]

RC = {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 8.5,
    "figure.labelsize": 8,
    "mathtext.fontset": "dejavusans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlepad": 4,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=CYCLE),
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "errorbar.capsize": 2.5,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.3,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.02,
    "figure.constrained_layout.h_pad": 0.02,
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,  # embed TrueType, so the text stays text in the PDF
}


def size(aspect: float, width: float = TEXT_WIDTH) -> tuple[float, float]:
    """(width, height) in inches for a figure `aspect` (height / width) times as tall as wide."""
    return width, round(width * aspect, 3)


def color(method: str, default: str | None = None) -> str:
    """The colour of a method name, as the analyses spell it: "compiled", "GBPR (xavier)",
    "mixed:0.25", "GP". Anything else gets `default`, or raises if there is none."""
    key = method.split("(")[-1].rstrip(")").strip() if "(" in method else method
    key = "mixed" if key.startswith("mixed") else key
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    if default is None:
        raise KeyError(f"no colour for method {method!r}")
    return default


def paper_style(fn):
    """Run a figure function (building and saving its figure) under `RC`."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(RC):
            return fn(*args, **kwargs)
    return wrapper
