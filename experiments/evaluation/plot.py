"""Figures and summary tables of the tuned evaluation (F61) across the three benchmarks.

    python experiments/evaluation/analyze.py --version v2 --benchmark <b>   # each benchmark first
    python experiments/evaluation/plot.py --version v2

Reads the evaluation runs (`evaluation_<b>/runs.csv`, `val_curves.csv.gz`), the tuned GP
(`gp_evaluation_<b>/runs.csv`), BFS (`bfs_evaluation_<b>/bfs_budget5000_runs.csv`, F67), the `eval_<b>_summary.csv` tables `analyze.py` writes, the
tuning runs (`tuning`, `noise_tuning`, `gp_tuning`) and the TracrBench architectures. Writes,
with <t> the threshold tag (_99, _100):

    figures/eval_pass1_<t>.pdf          pass@1 per method and benchmark; GBPR's rows follow the
                                        initialization sweep (noise_eval summaries)
    figures/eval_by_order_<t>.pdf       pass@1 by mutation order, one panel per benchmark
    figures/eval_accuracy.pdf           % of runs with test error at most x; before repair
    figures/eval_curves.pdf             % of runs that fit the validation set after each epoch count
    figures/eval_time_<t>.pdf           % of runs repaired within a wall-clock time
    figures/eval_budget_<t>.pdf         GP and BFS pass@1 against candidate programs evaluated
    figures/eval_size_<t>.pdf           TracrBench pass@1 by model size (quartiles of parameters)
    figures/eval_paired_<t>.pdf         paired pass@1 differences, CIs over mutants and programs
    figures/eval_per_program_<t>.pdf    pass@1 per program through the sweep, pooled pass@1 marked
    figures/tuning_sensitivity.pdf      tuning mutants repaired per learning rate / GP setting
    tables/eval_main_<t>.tex            pass@1 [95% CI over mutants] per method and benchmark
    tables/eval_cost.tex                median run time per method and benchmark
    tables/eval_per_program_<b>_<t>.tex pass@1 per program and method, pooled row last

The main text uses the _100 versions (repaired = test accuracy 1); the _99 versions and
eval_accuracy (which shows both thresholds) are for the appendix.

Every figure is drawn in the paper style (`rasping.style`); single-panel figures are half the
text width, so they print at the same type size at `width=0.5\\textwidth`.
"""

import importlib.util
import math

import click
import numpy as np
import pandas as pd

from rasping import analysis, tuning
from rasping.benchmarks import BENCHMARKS
from rasping.config import (
    EVALUATION,
    GP_TUNING,
    METHOD_LABEL,
    NOISE_EVALUATION,
    NOISE_PILOT,
    NOISE_TUNING,
    REPO_ROOT,
    THRESHOLDS,
    TUNING,
)
from rasping.results import load_runs, results_dir
from rasping.style import MUTED, NEUTRAL, TEXT, TEXT_WIDTH, color, paper_style, size
from rasping.tables import artifact_path, latex_table, save_figure, tt, write_table

_spec = importlib.util.spec_from_file_location("evaluation_analyze", REPO_ROOT / "experiments/evaluation/analyze.py")
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)

BENCHMARKS_ORDER = ("raspbugs", "interpbench", "tracrbench")
TITLES = {"raspbugs": "RaspBugs", "interpbench": "InterpBench", "tracrbench": "TracrBench"}
STARTS = evaluation.STARTS  # compiled, rescaled, xavier
SYMBOLIC = ["GP", "BFS"]  # the symbolic baselines: tuned GP (F60) and BFS (F67)
METHODS = [*STARTS, *SYMBOLIC]
LABELS = {"compiled": f"{METHOD_LABEL}, compiled", "rescaled": f"{METHOD_LABEL}, rescaled",
          "xavier": f"{METHOD_LABEL}, Xavier", "GP": "GP", "BFS": "BFS",
          **{m: f"{METHOD_LABEL}, mixed \u03b1 = {a:g}" for a, m in zip(NOISE_EVALUATION.alphas,
                                                                     NOISE_EVALUATION.starts())}}
#: The headline rows: GBPR's starts along the initialization sweep (compiled, then rescaled at
#: alpha 0, the mixed starts, Xavier at alpha 1), then the symbolic baselines. Every alpha is
#: shown; none is picked.
HEADLINE = ["compiled", "rescaled", *NOISE_EVALUATION.starts(), "xavier", *SYMBOLIC]


def tex_label(m: str) -> str:
    return LABELS[m].replace("\u03b1", r"$\alpha$")


def headline_summaries(version: str, runs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """pass@1 summaries with every headline row: the sweep's tables (`noise_eval_<b>_summary`),
    checked against the evaluation's own (`eval_<b>_summary`) on the rows they share, plus BFS
    (computed here from its runs, F67)."""
    out = {}
    for b in BENCHMARKS_ORDER:
        sweep = pd.read_csv(artifact_path(version, "tables", f"noise_eval_{b}_summary.csv"))
        own = pd.read_csv(artifact_path(version, "tables", f"eval_{b}_summary.csv"))
        both = own.merge(sweep, on=["method", "threshold"], suffixes=("", "_sweep"))
        if len(both) != len(own) or not np.allclose(both["pass1"], both["pass1_sweep"]) \
                or not (both["mutants"] == both["mutants_sweep"]).all():
            raise ValueError(f"{b}: noise_eval and eval summaries disagree on the shared methods")
        bfs = pd.concat([analysis.pass_at_1_summary(analysis.per_mutant(runs[b][runs[b]["arm"] == "BFS"],
                                                                       threshold=th), ["BFS"]).assign(threshold=th)
                         for th in THRESHOLDS], ignore_index=True)
        sweep = pd.concat([sweep[sweep["method"] != "BFS"], bfs], ignore_index=True)
        missing = set(HEADLINE) - set(sweep["method"])
        if missing:
            raise ValueError(f"{b}: summary lacks {sorted(missing)}")
        out[b] = sweep
    return out
COLS = ["arm", "job_id", "seed", "program", "mutation_order", "test_accuracy", "seconds"]


def pct(v: float) -> str:
    """A whole-number label, with one decimal where rounding would show 100 (or 0) falsely."""
    return f"{v:.1f}" if (99.5 <= v < 100 or 0 < v < 0.5) else f"{v:.0f}"


def thr_tag(threshold: float) -> str:
    return f"{round(100 * threshold)}"


def rule(threshold: float) -> str:
    return "test accuracy = 1" if math.isclose(threshold, 1.0) else f"test accuracy \u2265 {threshold:g}"


# --------------------------------------------------------------------------- data

def load(version: str, benchmark: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(runs, starts): every run of the design, GBPR starts and GP, with `arm`, `test_accuracy`
    and `seconds` (wall time of the run); and the GBPR runs with all their columns."""
    ev = evaluation.evaluation_runs(load_runs(version, EVALUATION.experiment(benchmark)), benchmark)
    gp = evaluation.gp_runs(pd.read_csv(results_dir(version, f"gp_evaluation_{benchmark}") / "runs.csv"), benchmark)
    bfs = evaluation.bfs_runs(pd.read_csv(results_dir(version, evaluation.bfs_experiment(benchmark))
                                          / f"bfs_budget{EVALUATION.bfs_budget}_runs.csv"), benchmark)
    sym = [d.assign(seconds=d["duration_s"])[[*COLS, "num_programs"]] for d in (gp, bfs)]
    runs = pd.concat([ev.assign(seconds=ev["wall_time_s"])[COLS], *sym], ignore_index=True)
    return runs, ev


def val_curves(version: str, benchmark: str, ev: pd.DataFrame) -> pd.DataFrame:
    """The validation curves of exactly the runs in `ev` (start, seed and tuned rate)."""
    v = pd.read_csv(results_dir(version, EVALUATION.experiment(benchmark)) / "val_curves.csv.gz")
    lrs = dict(EVALUATION.learning_rates)
    v = v[(v["learning_rate"] - v["init"].map(lrs)).abs() <= 1e-12 * v["learning_rate"]]
    keep = ev[["job_id", "init", "seed"]].drop_duplicates()
    v = v.merge(keep, on=["job_id", "init", "seed"])
    n = v.groupby(["job_id", "init", "seed"]).ngroups
    if n != len(keep):
        raise ValueError(f"{benchmark}: validation curves for {n} of {len(keep)} runs")
    return v


# --------------------------------------------------------------------------- figures

def _legend_top(fig, ax, ncols=None):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=ncols or len(h))


@paper_style
def pass1_figure(summaries: dict[str, pd.DataFrame], threshold: float, version: str):
    """Headline: pass@1 at one threshold per method (rows: GBPR's starts along the initialization
    sweep, then GP) and benchmark (panels), with 95% CIs over mutants. The paper's main text
    uses test accuracy = 1; >= 0.99 goes to the appendix."""
    fig, axes = plt_subplots(1, len(summaries), size(0.4), sharey=True)
    fig.get_layout_engine().set(wspace=0.06)  # the last tick of a panel apart from the next one's first
    ys = {m: len(HEADLINE) - 1 - i for i, m in enumerate(HEADLINE)}
    for ax, (b, s) in zip(axes, summaries.items()):
        for m in HEADLINE:
            r = s[(s["method"] == m) & np.isclose(s["threshold"], threshold)].iloc[0]
            y, c = ys[m], color(m)
            ax.errorbar(r.pass1, y, xerr=[[r.pass1 - r.ci_lo], [r.ci_hi - r.pass1]], fmt="none", ecolor=c,
                        elinewidth=0.9, capsize=2, zorder=3)
            ax.scatter(r.pass1, y, s=24, color=c, edgecolor="white", linewidth=0.7, zorder=4)
            ax.annotate(pct(r.pass1), (r.ci_lo, y), xytext=(-3, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.5, color=MUTED)
        ax.set_title(TITLES[b])
        ax.set_xlim(0, 103)
        ax.set_xticks(range(0, 101, 25))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_ylim(-0.6, len(HEADLINE) - 0.4)
    axes[0].set_yticks([ys[m] for m in HEADLINE], [LABELS[m] for m in HEADLINE])
    fig.supxlabel(f"pass@1 (%); repaired: {rule(threshold)}")
    save_figure(fig, version, f"eval_pass1_{thr_tag(threshold)}.pdf")


def plt_subplots(nrows, ncols, figsize, **kw):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
    return fig, (axes[0] if nrows == 1 else axes)


@paper_style
def by_order_figure(runs: dict[str, pd.DataFrame], threshold: float, version: str):
    fig, axes = plt_subplots(1, len(runs), size(0.33), sharey=True)
    for ax, (b, r) in zip(axes, runs.items()):
        pm = analysis.per_mutant(r, threshold=threshold)
        t = analysis.pass_at_1(pm, by="mutation_order", methods=METHODS)
        t = t[t["mutation_order"] != "All"]
        orders = sorted(t["mutation_order"].astype(int).unique())
        for i, m in enumerate(METHODS):
            tm = t[t["method"] == m]
            x = tm["mutation_order"].astype(int) + (i - (len(METHODS) - 1) / 2) * 0.07
            ax.errorbar(x, tm["pass1"], yerr=[tm["pass1"] - tm["ci_lo"], tm["ci_hi"] - tm["pass1"]], marker="o",
                        markersize=3.5, color=color(m), lw=1.2, elinewidth=0.8, capsize=1.5, label=LABELS[m])
        ax.set_title(TITLES[b])
        ax.set_xticks(orders)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("pass@1 (%)")
    fig.supxlabel("Mutation order (number of mutations)")
    _legend_top(fig, axes[0])
    save_figure(fig, version, f"eval_by_order_{thr_tag(threshold)}.pdf")


@paper_style
def accuracy_figure(runs: dict[str, pd.DataFrame], before: dict[str, pd.Series], version: str):
    """% of runs whose test error is at most x, per method, with the buggy programs before repair
    (one per mutant) in grey. At x = 0 this is pass@1 at test accuracy = 1, at x = 1% pass@1 at
    >= 0.99 (dotted lines); the x axis is linear below one error in 5000 and logarithmic above."""
    grid = np.concatenate([[0], np.geomspace(0.005, 100, 1200)])
    err = lambda acc: 100 * (1 - np.asarray(acc, dtype=float))  # noqa: E731
    fig, axes = plt_subplots(1, len(runs), size(0.33), sharey=True)
    fig.get_layout_engine().set(wspace=0.06)  # "100" apart from the next panel's "0"
    for ax, (b, r) in zip(axes, runs.items()):
        for x in (0, 100 * (1 - min(THRESHOLDS))):
            ax.axvline(x, color=MUTED, lw=0.7, ls=":", zorder=1)
        # error <= x  <=>  -error >= -x; a 1e-9 tolerance keeps exact thresholds exact
        share = lambda acc: analysis.share_at_least(-err(acc) + 1e-9, -grid)  # noqa: E731
        ax.plot(grid, share(before[b]), color=NEUTRAL, lw=1.3, label="before repair", drawstyle="steps-post")
        for m in METHODS:
            ax.plot(grid, share(r.loc[r["arm"] == m, "test_accuracy"]), color=color(m), lw=1.3, label=LABELS[m],
                    drawstyle="steps-post")
        ax.set_xscale("symlog", linthresh=0.02, linscale=0.4)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 0.1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_title(TITLES[b])
        ax.set_ylim(0, 102)
        ax.grid(True, axis="both")
    axes[0].set_ylabel("Runs with test error\n\u2264 x (%)")
    fig.supxlabel("Test error x (%)")
    _legend_top(fig, axes[0], ncols=4)
    save_figure(fig, version, "eval_accuracy.pdf")


@paper_style
def curves_figure(curves: dict[str, pd.DataFrame], version: str):
    """% of runs whose validation accuracy has reached 100% (every validation sequence right)
    after each number of epochs, per start. Fitting validation is what ends a successful run;
    a run can still miss on the test set, so the right end sits above test pass@1. (Median
    validation accuracy saturates near 100% and hid the differences, QA audit.)"""
    from rasping.config import TrainConfig

    fig, axes = plt_subplots(1, len(curves), size(0.33), sharey=True)
    for ax, (b, v) in zip(axes, curves.items()):
        n = int(v["val_eval"].max()) + 1
        for s in STARTS:
            m = analysis.held_matrix(v[v["init"] == s], length=n, hold="max")
            fit = 100 * (np.maximum.accumulate(m, axis=1) >= 1 - 1e-12).mean(axis=0)
            x = np.arange(n) * TrainConfig.val_every + 1  # validation follows epochs 0, 10, ... (0-based)
            ax.plot(x, fit, color=color(s), lw=1.3, label=LABELS[s], drawstyle="steps-post")
        ax.set_xscale("log")
        ax.set_xlim(1, (n - 1) * TrainConfig.val_every + 1)
        ax.set_title(TITLES[b])
        ax.set_ylim(0, 102)
        ax.grid(True, axis="both")
    axes[0].set_ylabel("Runs that fit the\nvalidation set (%)")
    fig.supxlabel("Epochs trained")
    _legend_top(fig, axes[0], ncols=3)
    save_figure(fig, version, "eval_curves.pdf")


@paper_style
def time_figure(runs: dict[str, pd.DataFrame], threshold: float, version: str):
    """% of runs that end repaired within a wall-clock time: GBPR runs end at early stopping,
    GP runs when they find a program that fits the training set (or exhaust the budget)."""
    fig, axes = plt_subplots(1, len(runs), size(0.33), sharey=True)
    for ax, (b, r) in zip(axes, runs.items()):
        hi, lo = r["seconds"].max(), 10 ** np.floor(np.log10(r["seconds"].min()))
        grid = np.geomspace(lo, hi * 1.05, 800)
        for m in METHODS:
            d = r[r["arm"] == m]
            ax.plot(grid, analysis.share_repaired_within(d["seconds"], d["test_accuracy"] >= threshold, grid),
                    color=color(m), lw=1.3, label=LABELS[m], drawstyle="steps-post")
        ax.set_xscale("log")
        ax.set_xlim(lo, hi * 1.05)
        ax.set_title(TITLES[b])
        ax.set_ylim(0, 102)
        ax.grid(True, axis="both")
    axes[0].set_ylabel("Runs ended, repaired (%)")
    fig.supxlabel("Wall-clock time until the run ends (s)")
    _legend_top(fig, axes[0])
    save_figure(fig, version, f"eval_time_{thr_tag(threshold)}.pdf")


@paper_style
def size_figure(runs: pd.DataFrame, threshold: float, version: str, benchmark: str = "tracrbench"):
    """pass@1 by quartile of the compiled model's parameter count (mutants), per method."""
    arch = BENCHMARKS[benchmark].architectures()[["job_id", "n_params"]]
    pm = analysis.per_mutant(runs, threshold=threshold).merge(arch, on="job_id", how="left")
    if pm["n_params"].isna().any():
        raise ValueError(f"{benchmark}: no architecture for {pm.loc[pm['n_params'].isna(), 'job_id'].nunique()} mutants")
    sizes = pm.drop_duplicates("job_id").set_index("job_id")["n_params"]
    bins = pd.qcut(sizes, 4, labels=False)
    pm["bin"] = pm["job_id"].map(bins)
    mid = sizes.groupby(bins).median()
    edges = sizes.groupby(bins).agg(["min", "max"])
    t = analysis.pass_at_1(pm, by="bin", methods=METHODS)
    t = t[t["bin"] != "All"]
    fig, ax = plt_subplots(1, 1, size(0.72, TEXT_WIDTH / 2))
    ax = ax[0]
    for i, m in enumerate(METHODS):
        tm = t[t["method"] == m]
        x = np.arange(len(tm)) + (i - (len(METHODS) - 1) / 2) * 0.07
        ax.errorbar(x, tm["pass1"], yerr=[tm["pass1"] - tm["ci_lo"], tm["ci_hi"] - tm["pass1"]], marker="o",
                    markersize=3.5, color=color(m), lw=1.2, elinewidth=0.8, capsize=1.5, label=LABELS[m])
    fmt = lambda n: f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else f"{n:.0f}"  # noqa: E731
    ax.set_xticks(range(len(mid)), [f"{fmt(edges.loc[k, 'min'])}\u2013\n{fmt(edges.loc[k, 'max'])}" for k in mid.index])
    ax.set_xlabel(f"{TITLES[benchmark]}: parameters of the compiled model\n(quartiles of mutants)")
    ax.set_ylabel("pass@1 (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", ncols=2, fontsize=6.5)
    save_figure(fig, version, f"eval_size_{thr_tag(threshold)}.pdf")


@paper_style
def tuning_figure(lr_choice: pd.DataFrame, gp_choice: pd.DataFrame, n_lr: int, n_gp: int, version: str):
    """Tuning mutants repaired on validation per setting: GBPR's starts per learning rate (left),
    the mixed starts of the initialization sweep (middle; xavier's curve is identical to
    alpha = 0.25's, hence the separate panel), and GP per population and tournament size
    (right). Rings mark the chosen settings."""
    fig, (a, m, b) = plt_subplots(1, 3, size(0.3), sharey=True)
    mixed = NOISE_EVALUATION.starts()
    markers = dict(zip(mixed, ["o", "s", "^"]))
    dashes = dict(zip(mixed, ["-", (0, (4, 1.5)), (0, (1, 1))]))
    for s, g in lr_choice.groupby("init", sort=False):
        g = g.sort_values("learning_rate")
        ax = m if s in mixed else a
        lab = f"\u03b1 = {s.split(':')[1]}" if s in mixed else LABELS[s].split(", ")[-1]
        y = 100 * g["val_100"] / n_lr
        ax.plot(g["learning_rate"], y, color=color(s), ls=dashes.get(s, "-"), lw=1.2, marker=markers.get(s, "o"),
                markersize=3, label=lab)
        ch = g[g["chosen"]]
        ax.scatter(ch["learning_rate"], 100 * ch["val_100"] / n_lr, s=60, facecolor="none", edgecolor=TEXT,
                   linewidth=0.8, zorder=5)
    for ax, title in ((a, f"{METHOD_LABEL} starts"), (m, f"{METHOD_LABEL}, mixed starts")):
        ax.set_xscale("log")
        ax.set_xlabel("Learning rate")
        ax.set_title(title)
        ax.legend(loc="lower center", fontsize=6.5)
    a.set_ylabel(f"Tuning mutants repaired\non validation (%, n = {n_lr})")
    ks = sorted(gp_choice["tournament_k"].unique())
    chosen_k = gp_choice.loc[gp_choice["chosen"], "tournament_k"].iloc[0]
    others = iter(["#f0a070", "#7a3500", "#b0b0b0"])
    shades = {k: color("GP") if k == chosen_k else next(others) for k in ks}
    for k, g in gp_choice.groupby("tournament_k"):
        g = g.sort_values("population_size")
        b.plot(g["population_size"], 100 * g["val_100"] / n_gp, color=shades[k], lw=1.2, marker="o", markersize=3,
               label=f"tournament {k}", zorder=3 if k == chosen_k else 2)
        ch = g[g["chosen"]]
        b.scatter(ch["population_size"], 100 * ch["val_100"] / n_gp, s=60, facecolor="none", edgecolor=TEXT,
                  linewidth=0.8, zorder=5)
    b.set_xscale("log", base=2)
    pops = sorted(gp_choice["population_size"].unique())
    b.set_xticks(pops, [str(p) for p in pops])
    b.minorticks_off()
    b.set_xlabel("Population size")
    b.set_title(f"GP (n = {n_gp})" if n_gp != n_lr else "GP")
    b.legend(loc="lower right", fontsize=6.5)
    for ax in (a, m, b):
        ax.set_ylim(40, 102)
        ax.grid(True, axis="both")
    save_figure(fig, version, "tuning_sensitivity.pdf")


@paper_style
def budget_figure(runs: dict[str, pd.DataFrame], threshold: float, version: str):
    """pass@1 of the symbolic baselines against the number of candidate programs they may
    evaluate (up to the registered budget): a run counts as repaired at budget B if it found a
    program that fits the training set within B candidates and that program reaches the
    threshold on the test set. The slope at the right edge shows whether a larger budget would
    still help (Zf9r). GP's flat start is generation 0 (2,560 random programs at population 128,
    F60)."""
    budget = EVALUATION.bfs_budget
    grid = np.arange(0, budget + 1, 10)
    fig, axes = plt_subplots(1, len(runs), size(0.33), sharey=True)
    for ax, (b, r) in zip(axes, runs.items()):
        for m in SYMBOLIC:
            d = r[r["arm"] == m]
            if d["num_programs"].max() > budget:
                raise ValueError(f"{b} {m}: runs beyond the budget {budget}")
            ok = d["test_accuracy"] >= threshold
            ax.plot(grid, analysis.share_repaired_within(d["num_programs"], ok, grid), color=color(m), lw=1.3,
                    label=LABELS[m], drawstyle="steps-post")
        ax.set_xlim(0, budget)
        ax.set_title(TITLES[b])
        ax.set_ylim(0, 102)
        ax.grid(True, axis="both")
    axes[0].set_ylabel("pass@1 (%)")
    fig.supxlabel(f"Candidate programs evaluated (budget {budget:,}); repaired: {rule(threshold)}")
    _legend_top(fig, axes[0])
    save_figure(fig, version, f"eval_budget_{thr_tag(threshold)}.pdf")


PAIRS = [("rescaled", "compiled"), ("xavier", "compiled"), ("xavier", "rescaled"),
         ("compiled", "GP"), ("rescaled", "GP"), ("xavier", "GP"),
         ("compiled", "BFS"), ("rescaled", "BFS"), ("xavier", "BFS")]


def short(m: str) -> str:
    return SHORT[m]


@paper_style
def paired_figure(runs: dict[str, pd.DataFrame], threshold: float, version: str):
    """Paired pass@1 differences (points) per comparison (rows) and benchmark (panels), on one
    shared x scale: the thick bar is the 95% CI over mutants, the thin one over programs
    (cluster bootstrap; RaspBugs has only 4 programs, so its program interval is rough)."""
    from matplotlib.lines import Line2D

    fig, axes = plt_subplots(1, len(runs), size(0.44), sharey=True, sharex=True)
    ys = {p: len(PAIRS) - 1 - i for i, p in enumerate(PAIRS)}
    for ax, (b, r) in zip(axes, runs.items()):
        pm = analysis.per_mutant(r, threshold=threshold)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        for a, ref in PAIRS:
            d = analysis.paired_difference_clustered(pm, a, ref)
            y, c = ys[(a, ref)], color(a)
            ax.plot([d["cl_lo"], d["cl_hi"]], [y, y], color=c, lw=0.8, zorder=2)
            ax.plot([d["ci_lo"], d["ci_hi"]], [y, y], color=c, lw=3.2, solid_capstyle="butt", zorder=3)
            ax.scatter(d["diff"], y, s=14, color=c, edgecolor="white", linewidth=0.7, zorder=4)
        ax.set_title(TITLES[b])
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_ylim(-0.6, len(PAIRS) - 0.4)
    axes[0].set_yticks(list(ys.values()), [f"{short(a)} \u2212 {short(ref)}" for a, ref in ys])
    fig.supxlabel("Difference in pass@1 (points; > 0: the first method repairs more)")
    key = [Line2D([], [], color=MUTED, lw=3.2, solid_capstyle="butt"), Line2D([], [], color=MUTED, lw=0.8)]
    fig.legend(key, ["95% CI over mutants", "95% CI over programs"], loc="outside upper center", ncols=2)
    save_figure(fig, version, f"eval_paired_{thr_tag(threshold)}.pdf")


# --------------------------------------------------------------------------- per program

SHORT = {"compiled": "compiled", "rescaled": "rescaled", "xavier": "Xavier", "GP": "GP", "BFS": "BFS",
         **{m: f"\u03b1 = {a:g}" for a, m in zip(NOISE_EVALUATION.alphas, NOISE_EVALUATION.starts())}}
#: x tick labels of the per-program figure: the sweep's ends carry their alpha
TICKS = SHORT | {"rescaled": "rescaled (\u03b1 = 0)", "xavier": "Xavier (\u03b1 = 1)"}


def spread_ties(values, centre: float, step: float = 0.045, width: float = 0.32) -> np.ndarray:
    """x positions for a column of dots: dots with the same value (to 0.5 points) are spread
    side by side around `centre`, so a pile of ties (e.g. many programs at 100%) shows its size."""
    v = np.round(np.asarray(values, dtype=float) * 2) / 2
    x = np.full(len(v), centre, dtype=float)
    for val in np.unique(v):
        idx = np.flatnonzero(v == val)
        if len(idx) > 1:
            w = min(width, step * (len(idx) - 1) / 2)
            x[idx] = centre + np.linspace(-w, w, len(idx))
    return x


def per_program(version: str, runs: dict[str, pd.DataFrame], threshold: float) -> dict[str, pd.DataFrame]:
    """pass@1 per program (rows) and headline method (columns), with each program's mutant
    count: the sweep's per-program tables (`noise_eval_<b>_per_program`), checked against the
    evaluation runs on the methods they share."""
    out = {}
    for b, r in runs.items():
        t = pd.read_csv(artifact_path(version, "tables", f"noise_eval_{b}_per_program.csv"))
        t = t[np.isclose(t["threshold"], threshold)].set_index("program")
        pm = analysis.per_mutant(r, threshold=threshold)
        own = 100 * pm.groupby(["program", "method"])["pass1"].mean().unstack()
        shared = [m for m in METHODS if m in t.columns]
        if set(own.index) != set(t.index) or not np.allclose(own[shared], t.loc[own.index, shared], atol=0.051):  # stored to 0.1
            raise ValueError(f"{b}: noise_eval per-program table disagrees with the evaluation runs")
        t = t.assign(BFS=own["BFS"])[HEADLINE].copy()
        t.insert(0, "mutants", r.drop_duplicates("job_id").groupby("program").size())
        out[b] = t.sort_index()
    return out


@paper_style
def per_program_figure(tables: dict[str, pd.DataFrame], summaries: dict[str, pd.DataFrame], threshold: float,
                       version: str):
    """pass@1 of each program (one line per program through GBPR's starts: compiled, then the
    initialization sweep from rescaled at alpha 0 to Xavier at alpha 1; GP and BFS apart, unjoined) and
    the pooled pass@1 over all mutants (black tick), per benchmark. Tied programs are spread
    side by side. Programs of the noise pilot (F63, F64: picked because these references fell
    short on them) are drawn darker. RaspBugs' four programs are named."""
    from matplotlib.lines import Line2D

    gbpr = [m for m in HEADLINE if m not in SYMBOLIC]
    fig, axes = plt_subplots(1, len(tables), size(0.4), sharey=True)
    for ax, (b, t) in zip(axes, tables.items()):
        named = len(t) <= 4
        # a gap after compiled: compiled -> rescaled changes the scale, not alpha
        xs = {m: i + (0.5 if i else 0) for i, m in enumerate(gbpr)}
        for i, m in enumerate(SYMBOLIC):
            xs[m] = xs[gbpr[-1]] + (2.2 if named else 1.1) + i
        x = {m: spread_ties(t[m], xs[m]) for m in HEADLINE}
        pilot = t.index.isin([p for bb, p in NOISE_PILOT.programs if bb == b])
        for j, (prog, row) in enumerate(t.iterrows()):
            ax.plot([x[m][j] for m in gbpr], row[gbpr].to_numpy(float), color=MUTED if pilot[j] else NEUTRAL,
                    lw=0.7, alpha=0.7 if pilot[j] else (0.5 if len(t) <= 20 else 0.3), zorder=1)
        if named:  # names beside the Xavier end, at least 7 points apart, with leader lines
            ends = t[gbpr[-1]].sort_values(ascending=False)
            spots = []
            for y in ends:
                spots.append(min(y, spots[-1] - 7) if spots else y)
            for (prog, y), spot in zip(ends.items(), spots):
                ax.annotate(str(prog), (x[gbpr[-1]][t.index.get_loc(prog)], y), xytext=(xs[gbpr[-1]] + 0.55, spot),
                            textcoords="data", va="center", fontsize=6, color=MUTED,
                            arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.5, shrinkA=0, shrinkB=2))
        for m in HEADLINE:
            ax.scatter(x[m], t[m], s=9, color=color(m), alpha=0.85, linewidth=0, zorder=2)
            s = summaries[b]
            pooled = s[(s["method"] == m) & np.isclose(s["threshold"], threshold)].iloc[0].pass1
            ax.plot([xs[m] - 0.36, xs[m] + 0.36], [pooled, pooled], color=TEXT, lw=1.4, zorder=3,
                    solid_capstyle="butt")
        ax.set_title(f"{TITLES[b]} ({len(t)} programs)")
        ax.set_xticks(list(xs.values()), [TICKS[m] for m in xs], rotation=90)
        ax.set_xlim(-0.6, xs[SYMBOLIC[-1]] + 0.6)
        ax.set_ylim(-2, 102)
        ax.grid(False, axis="x")
    axes[0].set_ylabel("pass@1 per program (%)")
    fig.supxlabel(f"Repaired: {rule(threshold)}")
    key = [Line2D([], [], color=TEXT, lw=1.4, solid_capstyle="butt"), Line2D([], [], color=NEUTRAL, lw=0.8),
           Line2D([], [], color=MUTED, lw=0.8)]
    fig.legend(key, ["all mutants (pooled)", "one program", "noise-pilot program"], loc="outside upper center",
               ncols=3)
    save_figure(fig, version, f"eval_per_program_{thr_tag(threshold)}.pdf")


def per_program_table(t: pd.DataFrame, summary: pd.DataFrame, benchmark: str, threshold: float, version: str):
    """pass@1 per program and headline method, with the pooled row last."""
    header = ["Program", "Mutants", *[SHORT[m].replace("\u03b1", r"$\alpha$") for m in HEADLINE]]
    rows = [[tt(p), int(r["mutants"]), *[f"{r[m]:.1f}" for m in HEADLINE]] for p, r in t.iterrows()]
    at = summary[np.isclose(summary["threshold"], threshold)].set_index("method")["pass1"]
    rows.append([r"\textbf{All}", int(t["mutants"].sum()), *[f"{at[m]:.1f}" for m in HEADLINE]])
    tex = latex_table(header, rows, align="lr" + "r" * len(HEADLINE), midrule_before_last=True)
    if len(rows) > 30:  # fits one page (TracrBench, 58 programs)
        tex = "{\\footnotesize\n" + tex + "}\n"
    write_table(version, f"eval_per_program_{benchmark}_{thr_tag(threshold)}.tex", tex)


# --------------------------------------------------------------------------- tables

def main_table(summaries: dict[str, pd.DataFrame], threshold: float, version: str):
    """pass@1 [95% CI over mutants] at one threshold per method (rows, as in the headline
    figure) and benchmark (columns). Main text: test accuracy = 1; appendix: >= 0.99."""
    header = ["Method", *[f"{TITLES[b]} ({int(s['mutants'].iloc[0])})" for b, s in summaries.items()]]
    rows = []
    for m in HEADLINE:
        cells = []
        for s in summaries.values():
            r = s[(s["method"] == m) & np.isclose(s["threshold"], threshold)].iloc[0]
            cells.append(f"{r.pass1:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}]")
        rows.append([tex_label(m), *cells])
    tex = latex_table(header, rows, align="l" + "c" * len(summaries))
    write_table(version, f"eval_main_{thr_tag(threshold)}.tex", tex)


def cost_table(runs: dict[str, pd.DataFrame], version: str, threshold: float = 1.0):
    """Median wall-clock minutes per run, over all runs and over the repaired ones."""
    header = ["Method", *[TITLES[b] for b in runs]]
    rows = []
    for m in METHODS:
        cells = []
        for r in runs.values():
            d = r[r["arm"] == m]
            rep = d[d["test_accuracy"] >= threshold]
            cells.append(f"{d['seconds'].median() / 60:.0f} ({rep['seconds'].median() / 60:.0f})")
        rows.append([LABELS[m], *cells])
    write_table(version, "eval_cost.tex", latex_table(header, rows, align="l" + "c" * len(runs)))


# --------------------------------------------------------------------------- main

def tuning_choices(version: str):
    runs = load_runs(version, "tuning", with_mutant_info=False)
    runs = runs[runs["run_dir"].str.contains(f"/tuning/{TUNING.stage}/")]
    lr = tuning.choose_learning_rates(runs)
    noise = tuning.choose_learning_rates(load_runs(version, NOISE_EVALUATION.tuning_experiment,
                                                   with_mutant_info=False), NOISE_TUNING)
    gp_runs = pd.read_csv(results_dir(version, "gp_tuning") / "runs.csv")
    gp = tuning.choose_gp(gp_runs)
    n_gp = gp_runs[(gp_runs["budget"] == GP_TUNING.budget) & (gp_runs["seed"] == GP_TUNING.seed)]["job_id"].nunique()
    lr_all = pd.concat([lr, noise], ignore_index=True)
    return lr_all, gp, int(lr["runs"].max()), n_gp


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    loaded = {b: load(version, b) for b in BENCHMARKS_ORDER}
    runs = {b: r for b, (r, _) in loaded.items()}
    summaries = headline_summaries(version, runs)
    before = {b: ev.drop_duplicates("job_id")["initial_test_accuracy"] for b, (_, ev) in loaded.items()}
    for b, (r, _) in loaded.items():
        print(f"{b}: {r['job_id'].nunique()} mutants, {len(r)} runs ({r.groupby('arm').size().to_dict()})")

    for th in THRESHOLDS:
        pass1_figure(summaries, th, version)
        main_table(summaries, th, version)
        progs = per_program(version, runs, th)
        per_program_figure(progs, summaries, th, version)
        for b, t in progs.items():
            per_program_table(t, summaries[b], b, th, version)
    cost_table(runs, version)
    accuracy_figure(runs, before, version)
    for th in THRESHOLDS:
        budget_figure(runs, th, version)
        by_order_figure(runs, th, version)
        time_figure(runs, th, version)
        size_figure(runs["tracrbench"], th, version)
        paired_figure(runs, th, version)
    curves_figure({b: val_curves(version, b, ev) for b, (_, ev) in loaded.items()}, version)
    tuning_figure(*tuning_choices(version), version)


if __name__ == "__main__":
    main()
