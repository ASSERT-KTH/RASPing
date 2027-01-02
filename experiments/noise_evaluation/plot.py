"""The initialization sweep (F64 amendment): pass@1 against alpha, from the compiled structure
(rescaled, alpha 0) to random (xavier, alpha 1), one panel per benchmark, with GBPR from the
unscaled compiled weights and the tuned GP as reference lines.

Each weight tensor starts as sqrt(1-alpha) * rescaled + sqrt(alpha) * a Xavier draw
(`Model.set_mixed_weights`); tensors that compile to all zeros get only the noise term. Points
are pass@1 with per-point 95% bootstrap CIs over mutants (marginal: not paired, not clustered
by program; the paired comparisons are in `noise_eval_<benchmark>_paired.csv`). Every point runs
at its own tuned learning rate (F64).

Reads the summary tables `experiments/noise_evaluation/analyze.py` writes
(`noise_eval_<benchmark>_summary.csv`); run that for every benchmark first.

    python experiments/noise_evaluation/plot.py --version v2

Writes `figures/noise_sweep_<t>.pdf` per threshold in `config.THRESHOLDS` (tag _99 or _100).
"""

import click
import matplotlib as mpl
import pandas as pd

from rasping.config import METHOD_LABEL, NOISE_EVALUATION, THRESHOLDS
from rasping.style import MUTED, RC, color, paper_style, size
from rasping.tables import artifact_path, save_figure

TITLES = {"raspbugs": "RaspBugs", "interpbench": "InterpBench", "tracrbench": "TracrBench"}
ORDER = ("raspbugs", "interpbench", "tracrbench")  # lowest to highest rescaled pass@1
REFERENCES = {"compiled": (f"{METHOD_LABEL}, compiled", "--"), "GP": ("GP", ":")}  # label, line style
FIGSIZE = size(0.4)  # the paper's figure style (`rasping.style`)
YMIN = 0  # from 0, like every other pass@1 axis of the paper (QA audit)


def thr_tag(threshold: float) -> str:
    """File-name tag of a threshold, as the other v2 figures: 0.99 -> "99", 1.0 -> "100"."""
    return f"{round(100 * threshold)}"


def _at(summary: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return summary[(summary["threshold"] - threshold).abs() < 1e-9].set_index("method")


def sweep_points(summary: pd.DataFrame, threshold: float, design=NOISE_EVALUATION) -> pd.DataFrame:
    """(alpha, method, pass1, ci_lo, ci_hi) along the sweep: rescaled at 0, each mixed start at
    its alpha, xavier at 1. Raises if a point is missing."""
    s = _at(summary, threshold)
    arms = [(0.0, "rescaled"), *zip(design.alphas, design.starts()), (1.0, "xavier")]
    missing = [m for _, m in arms if m not in s.index]
    if missing:
        raise ValueError(f"summary at {threshold} lacks {missing}")
    return pd.DataFrame([{"alpha": a, "method": m, **s.loc[m, ["pass1", "ci_lo", "ci_hi"]].to_dict()}
                         for a, m in arms])


def reference_levels(summary: pd.DataFrame, threshold: float) -> dict[str, float]:
    """pass@1 of the reference lines, compiled and GP; raises if either is missing."""
    s = _at(summary, threshold)["pass1"]
    missing = [m for m in REFERENCES if m not in s.index]
    if missing:
        raise ValueError(f"summary at {threshold} lacks the reference(s) {missing}")
    return {m: float(s[m]) for m in REFERENCES}


@paper_style
def sweep_figure(summaries: dict[str, pd.DataFrame], threshold: float, design=NOISE_EVALUATION):
    # An explicit Agg canvas: the layout engine measures text with it, so the layout (and the PDF
    # bytes) do not depend on the session's matplotlib backend.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    benchmarks = [b for b in ORDER if b in summaries]
    data = {b: (sweep_points(summaries[b], threshold, design), reference_levels(summaries[b], threshold))
            for b in benchmarks}
    lowest = min(min(p["ci_lo"].min(), *r.values()) for p, r in data.values())
    if lowest < YMIN:
        raise ValueError(f"a plotted value ({lowest:.1f}) is below the y-axis floor {YMIN}")
    fig = Figure(figsize=FIGSIZE, layout="constrained")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(wspace=0.07)  # room between "xavier" and the next "rescaled"
    axes = fig.subplots(1, len(benchmarks), sharey=True, squeeze=False)
    sweep = color("mixed")
    for ax, b in zip(axes[0], benchmarks):
        pts, refs = data[b]
        lower = min(refs, key=lambda k: (refs[k], k))  # one label below its line, even on a tie
        for name, level in refs.items():
            label, ls = REFERENCES[name]
            ax.axhline(level, color=color(name), lw=1, ls=ls, zorder=1)
            # both labelled at the left edge, the lower line's label below it and the higher one's
            # above, so they never share a spot even when the two levels are close (TracrBench)
            below = name == lower
            ax.annotate(f"{label} {level:.0f}", (0.0, level), xycoords=("axes fraction", "data"),
                        xytext=(2, -2.5 if below else 3), textcoords="offset points", ha="left",
                        va="top" if below else "bottom", fontsize=7, color=MUTED)
        x, y = pts["alpha"].to_numpy(), pts["pass1"].to_numpy()
        # the ends are the rescaled and Xavier starts, in their own colours; the mixed starts between
        cols = [color(m) for m in pts["method"]]
        ax.plot(x, y, color=sweep, zorder=3)
        # above the markers, so CIs narrower than a marker (TracrBench, about +-1 point) still show
        for xi, yi, lo, hi, c in zip(x, y, pts["ci_lo"], pts["ci_hi"], cols):
            ax.errorbar(xi, yi, yerr=[[yi - lo], [hi - yi]], fmt="none", ecolor=c, elinewidth=0.9, capthick=0.9,
                        zorder=5)
        ax.scatter(x, y, s=22, color=cols, edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_title(TITLES[b])
        ax.set_xticks([0, *design.alphas, 1])
        ax.set_xticklabels(["0\nrescaled", *(f"{a:g}" for a in design.alphas), "1\nXavier"])
        ax.set_xlim(-0.08, 1.08)
        ax.set_yticks(range(YMIN, 101, 20))
    axes[0][0].set_ylabel("pass@1 (%)")
    axes[0][0].set_ylim(YMIN, 101)
    fig.supxlabel(r"Start $\alpha$: from the rescaled compiled weights ($\alpha$ = 0) to Xavier random ($\alpha$ = 1)")
    return fig


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    summaries = {b: pd.read_csv(artifact_path(version, "tables", f"noise_eval_{b}_summary.csv"))
                 for b in NOISE_EVALUATION.benchmarks}
    for th in THRESHOLDS:
        with mpl.rc_context(RC):  # savefig reads the paper style's save settings too
            save_figure(sweep_figure(summaries, th), version, f"noise_sweep_{thr_tag(th)}.pdf")


if __name__ == "__main__":
    main()
