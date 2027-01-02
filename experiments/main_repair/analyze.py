"""Main repair results (paper §5.2, App. B).

    python experiments/main_repair/analyze.py --version v1_tmlr
    python experiments/main_repair/analyze.py --version v2
    python experiments/main_repair/analyze.py --version v2 --benchmark tracrbench   # v2_tracrbench_*

Reads results/<version>/main_repair/runs.csv; writes paper_artifacts/<version>/.

v1 (one compiled-start run per mutant): Table 1, Table 5, Figure 3 and Figure 7.
"Before" accuracies: v2 runs record the compiled mutant's accuracy on the full test
split; v1 only has the mutation oracle's accuracy on 50 test samples (F7).

v2 (several starts x seeds per mutant; `config.V2_INITS`, `V2_SEEDS`): every method is
reported by pass@1, the mean over seeds of "this run repaired the mutant", averaged over
mutants, with a 95% bootstrap CI over mutants (`analysis.pass_at_1`). GP and BFS (one
run per mutant, `results/<version>/symbolic_baselines/`) join the tables when present,
at `config.BASELINE_BUDGET`. The runs must be complete: every manifest mutant has every
start x seed and one GP/BFS record (`analysis.check_complete`).

Every table is written at each threshold in `config.THRESHOLDS` (tag _99 or _100): the
ranking of methods changes between 0.99 and 1.0, and GP/BFS only stop at 1.0 (F49).
Mutants of one program are not independent, so the summary and paired tables also give
a cluster-bootstrap CI over programs and the macro average over programs.
    tables/v2_summary_<t>.tex             pass@1, CI over mutants and over programs, macro
    tables/v2_summary.csv                 the same at every threshold, machine-readable
    tables/v2_pass1_per_program_<t>.tex   pass@1 per program x method, macro and pooled rows
    tables/v2_pass1_by_group_<t>.tex      pass@1 [CI] per method x program (TracrBench:
                                          attention / elementwise)
    tables/v2_pass1_by_order_<t>.tex      pass@1 [CI] per method x mutation order
    tables/v2_seed_agreement_<t>.tex      GBPR starts: mutants repaired in no / some / all seeds
    tables/v2_paired_<t>.tex              pass@1 differences between methods on the same mutants
    tables/v2_paired_clustered_<t>.tex    the same, pooled and macro, with CIs over programs
    tables/v2_order_trend_<t>.tex         change in pass@1 per mutation order, per method
    tables/v2_baseline_budgets_<t>.tex    GP/BFS pass@1 at each budget in `config.BASELINE_BUDGETS`
    figures/v2_pass1_by_order_<t>.pdf     pass@1 per mutation order with 95% CIs
"""

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rasping import analysis, raspbugs
from rasping.baselines import experiment as baseline_experiment
from rasping.baselines import records
from rasping.benchmarks import BENCHMARKS, REPAIR_EXPERIMENT
from rasping.config import (
    ARTIFACTS_DIR,
    BASELINE_BUDGET,
    BASELINE_BUDGETS,
    METHOD_LABEL,
    PROGRAMS,
    THRESHOLDS,
    V2_INITS,
    V2_SEEDS,
)
from rasping.programs import tracrbench_records
from rasping.results import load_runs, mutant_table, results_dir
from rasping.style import CYCLE, MUTED, NEUTRAL, TEXT_WIDTH, color, paper_style, size
from rasping.tables import artifact_path, latex_table, pct, save_figure, tt, write_table


def before_accuracy(df):
    if "initial_test_accuracy" in df.columns:
        return df["initial_test_accuracy"]
    oracle = {m.job_id: m.oracle_accuracy_50 for m in [*raspbugs.mutants(history=True), *raspbugs.mutants()]}
    return df["job_id"].map(oracle)


def table1(df, version):
    t = analysis.repair_rates(df, "program")
    rows = [[tt(r.program) if r.program != "All" else r"\textbf{All}", r.total, r.fixed, pct(r.pct)]
            for r in t.itertuples()]
    write_table(version, "table1_repair_by_program.tex", latex_table(
        ["Program", r"\# Mutants", r"\# Fixed ($\geq$99\%)", r"\% Fixed"], rows,
        midrule_before_last=True))


def table5(df, version):
    m = analysis.repair_matrix(df)
    rows = []
    for prog, r in m.iterrows():
        cells = ["--" if c is None else f"{c[0]}/{c[1]} ({100 * c[0] / c[1]:.1f}\\%)" for c in r]
        rows.append([tt(prog) if prog != "All" else r"\textbf{All}", *cells])
    header = ["Program", *[f"Order {c}" for c in m.columns[:-1]], "All"]
    write_table(version, "table5_repair_by_program_and_order.tex",
                latex_table(header, rows, midrule_before_last=True))


@paper_style
def histograms(df, by, panels, version, name, ncols):
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH, 1.9 * nrows + 0.3), squeeze=False)
    bins = np.linspace(0, 100, 51)
    after_color = color("compiled")
    for ax, key in zip(axes.flat, panels):
        d = df[df[by] == key]
        before, after = 100 * d["before"], 100 * d["test_accuracy"]
        # a same-colour edge keeps bins of one or two mutants visible as a sliver above the axis
        ax.hist(before, bins=bins, color=NEUTRAL, alpha=0.85, edgecolor=NEUTRAL, linewidth=0.6,
                label=f"before {METHOD_LABEL}")
        ax.hist(after, bins=bins, color=after_color, alpha=0.75, edgecolor=after_color, linewidth=0.6,
                label=f"after {METHOD_LABEL}")
        ax.axvline(before.median(), color="#595959", ls="--", lw=1, label="median")
        ax.axvline(after.median(), color=after_color, ls="--", lw=1)
        # beside the after-median line, on its emptier side
        right = after.median() < 60
        ax.text(after.median() + (2 if right else -2), 0.97, f"median\nbefore {before.median():.2f}%\n"
                f"after {after.median():.2f}%", transform=ax.get_xaxis_transform(),
                ha="left" if right else "right", va="top", fontsize=6.5, color=MUTED)
        label = key if by == "program" else f"Order {key}"
        ax.set_title(f"{label} ({len(d)} mutants)")
        ax.set_xlim(-3, 103)  # a median at 0% or 100% stays off the spine
        ax.set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel("Test accuracy (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mutants")
    spare = list(axes.flat)[len(panels):]
    for ax in spare:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if spare:
        spare[0].legend(handles, labels, loc="center")
    else:
        fig.legend(handles, labels, loc="outside upper center", ncols=3)
    save_figure(fig, version, name)


# --------------------------------------------------------------------------- v2

BASELINE_LABELS = {"gp": "GP", "bfs": "BFS"}
#: (a, b) pairs compared on the same mutants: each start against Xavier and against the
#: compiled weights, and GBPR's starts against the symbolic baselines.
PAIRS = [("compiled", "xavier"), ("rescaled", "xavier"), ("rescaled", "compiled")]


def method_label(m: str) -> str:
    return m if m in BASELINE_LABELS.values() else f"{METHOD_LABEL} ({m})"


def baseline_runs(version: str, budget: int, benchmark: str = "raspbugs") -> dict[str, pd.DataFrame]:
    """GP/BFS outcomes per mutant at `budget`, as runs tables (arm = "GP"/"BFS")."""
    out, meta = {}, mutant_table(version)
    for m, label in BASELINE_LABELS.items():
        runs_path, hist_path = records.table_paths(results_dir(version, baseline_experiment(benchmark)),
                                                   m, BASELINE_BUDGET)
        if not runs_path.exists():
            continue
        t = analysis.baseline_at_budget(pd.read_csv(runs_path), pd.read_csv(hist_path), budget)
        out[label] = t.merge(meta, on="job_id").assign(arm=label)
    return out


def cell(r) -> str:
    return f"{r.pass1:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}]"


def pass1_table(pm, by, keys, methods, version, name, key_label):
    t = analysis.pass_at_1(pm, by=by, methods=methods)
    rows = []
    for m in methods:
        tm = t[t["method"] == m].set_index(by)
        rows.append([method_label(m), *[cell(tm.loc[k]) if k in tm.index else "--" for k in keys],
                     cell(tm.loc["All"])])
    write_table(version, name, latex_table(["Method", *map(key_label, keys), "All"], rows))
    return t


def groups(benchmark: str) -> tuple[dict[str, str], list[str]]:
    """program -> group, and the groups in table order: RaspBugs by program; TracrBench by
    whether the program uses attention (its 58 programs are too many for columns)."""
    if benchmark == "raspbugs":
        return {p: p for p in PROGRAMS}, list(PROGRAMS)
    att = {r["name"]: r["uses_attention"] for r in tracrbench_records() if r["included"]}
    return {p: "attention" if a else "elementwise" for p, a in att.items()}, ["attention", "elementwise"]


def thr_tag(threshold: float) -> str:
    """File-name tag of a threshold: 0.99 -> "99", 1.0 -> "100"."""
    return f"{round(100 * threshold)}"


def ci_cell(p, lo, hi, sign="") -> str:
    return f"{p:{sign}.1f} [{lo:{sign}.1f}, {hi:{sign}.1f}]"


def check_complete(df, base, benchmark):
    """Every manifest mutant has every start x seed, and one GP/BFS record each (S3)."""
    ids = [m.job_id for m in BENCHMARKS[benchmark].mutants()]
    analysis.check_complete(df, ids, list(V2_INITS), list(V2_SEEDS))
    for label, b in base.items():
        analysis.check_complete(b, ids, [label], sorted(b["seed"].unique()))


def v2(df, version, benchmark="raspbugs"):
    """Every table is written once per threshold in `config.THRESHOLDS`, tagged _99 / _100."""
    prefix = "v2_" if benchmark == "raspbugs" else f"v2_{benchmark}_"
    ids = {m.job_id for m in BENCHMARKS[benchmark].mutants()}  # distinct mutants only (F59)
    df = df[df["job_id"].isin(ids)].assign(arm=lambda d: d["init"].map(analysis.init_arm))
    starts = [a for a in V2_INITS if a in set(df["arm"])] + sorted(set(df["arm"]) - set(V2_INITS))
    base = {k: b[b["job_id"].isin(ids)] for k, b in baseline_runs(version, BASELINE_BUDGET, benchmark).items()}
    check_complete(df, base, benchmark)
    cols = ["arm", "job_id", "seed", "program", "mutation_order", "test_accuracy"]
    runs = pd.concat([df[cols], *[b[cols] for b in base.values()]])
    group_of, group_keys = groups(benchmark)
    methods = starts + list(base)
    print(f"v2 {benchmark}: {df['job_id'].nunique()} mutants of {df['program'].nunique()} programs; "
          f"starts {starts} (seeds {sorted(df['seed'].unique())}); baselines {list(base) or 'none'}")
    summaries = []
    for threshold in THRESHOLDS:
        pm = analysis.per_mutant(runs, threshold=threshold)
        pm["group"] = pm["program"].map(group_of)
        summaries.append(v2_tables(pm, version, benchmark, prefix, starts, methods, base, group_keys,
                                   threshold).assign(threshold=threshold))
    summary = pd.concat(summaries)
    p = artifact_path(version, "tables", f"{prefix}summary.csv")
    summary.to_csv(p, index=False, float_format="%.3f")
    print(f"wrote {p.relative_to(ARTIFACTS_DIR.parent)}")


def v2_tables(pm, version, benchmark, prefix, starts, methods, base, group_keys, threshold, budgets=True):
    """`budgets`: also the GP/BFS pass@1 at each budget, from the v2 baseline runs."""
    tag = thr_tag(threshold)
    label = tt if benchmark == "raspbugs" else str.capitalize
    pass1_table(pm, "group", group_keys, methods, version, f"{prefix}pass1_by_group_{tag}.tex", label)
    orders = sorted(pm["mutation_order"].unique())
    by_order = pass1_table(pm, "mutation_order", orders, methods, version, f"{prefix}pass1_by_order_{tag}.tex",
                           lambda o: f"Order {o}")

    # pooled pass@1 with mutant- and program-level CIs, and the macro average over programs
    summary = analysis.pass_at_1_summary(pm, methods)
    write_table(version, f"{prefix}summary_{tag}.tex", latex_table(
        ["Method", "Mutants", "Programs", "pass@1", "95\\% CI (mutants)", "95\\% CI (programs)",
         "Macro pass@1 [95\\% CI (programs)]"],
        [[method_label(r.method), r.mutants, r.programs, f"{r.pass1:.1f}", f"[{r.ci_lo:.1f}, {r.ci_hi:.1f}]",
          f"[{r.cl_lo:.1f}, {r.cl_hi:.1f}]", ci_cell(r.macro, r.macro_lo, r.macro_hi)]
         for r in summary.itertuples()]))
    print(f"  threshold {threshold}:")
    for r in summary.itertuples():
        print(f"    {r.method:>9}: pass@1 {r.pass1:5.1f} mutant CI [{r.ci_lo:.1f}, {r.ci_hi:.1f}] "
              f"program CI [{r.cl_lo:.1f}, {r.cl_hi:.1f}]  macro {ci_cell(r.macro, r.macro_lo, r.macro_hi)}")

    # one row per program, one column per method; macro and pooled rows at the bottom
    per = pm.pivot_table(index="program", columns="method", values="pass1", aggfunc="mean") * 100
    n = pm[pm["method"] == methods[0]].groupby("program").size()
    rows = [[tt(prog), n[prog], *[f"{per.loc[prog, m]:.1f}" if m in per.columns else "--" for m in methods]]
            for prog in per.index]
    s = summary.set_index("method")
    rows.append([r"\textbf{Macro}", len(per), *[f"{s.loc[m, 'macro']:.1f}" for m in methods]])
    rows.append([r"\textbf{All}", int(n.sum()), *[f"{s.loc[m, 'pass1']:.1f}" for m in methods]])
    write_table(version, f"{prefix}pass1_per_program_{tag}.tex", latex_table(
        ["Program", "Mutants", *map(method_label, methods)], rows))

    s = analysis.seed_agreement(pm, starts)
    write_table(version, f"{prefix}seed_agreement_{tag}.tex", latex_table(
        ["Start", "Seeds", "None", "Some", "All", "pass@1", "pass@n"],
        [[r.method, r.seeds, pct(r.none), pct(r.some), pct(r.all), pct(r.pass1), pct(r.pass_n)]
         for r in s.itertuples()]))

    pairs = [(a, b) for a, b in PAIRS if a in methods and b in methods]
    pairs += [(a, b) for a in starts for b in base]
    rows, crows = [], []
    for a, b in pairs:
        d = analysis.paired_difference(pm.assign(program=pm["group"]), a, b, by="program").set_index("program")
        rows.append([f"{method_label(a)} $-$ {method_label(b)}",
                     *[f"{d.loc[p, 'diff']:+.1f} [{d.loc[p, 'ci_lo']:+.1f}, {d.loc[p, 'ci_hi']:+.1f}]"
                       if p in d.index else "--" for p in [*group_keys, "All"]],
                     f"{d.loc['All', 'a_better']}/{d.loc['All', 'b_better']}",
                     f"{d.loc['All', 'sign_p']:.2g}"])
        c = analysis.paired_difference_clustered(pm, a, b)
        crows.append([f"{method_label(a)} $-$ {method_label(b)}", c["mutants"],
                      ci_cell(c["diff"], c["ci_lo"], c["ci_hi"], "+"), f"[{c['cl_lo']:+.1f}, {c['cl_hi']:+.1f}]",
                      ci_cell(c["macro"], c["macro_lo"], c["macro_hi"], "+"),
                      f"{c['programs_a_better']}/{c['programs_b_better']}/{c['programs']}"])
        print(f"    {a} - {b}: {c['diff']:+.1f} mutant CI [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] "
              f"program CI [{c['cl_lo']:+.1f}, {c['cl_hi']:+.1f}] macro {c['macro']:+.1f} "
              f"[{c['macro_lo']:+.1f}, {c['macro_hi']:+.1f}] programs a/b better "
              f"{c['programs_a_better']}/{c['programs_b_better']}")
    write_table(version, f"{prefix}paired_{tag}.tex", latex_table(
        ["Difference (points)", *map(label, group_keys), "All", "Better (a/b)", "Sign test $p$"], rows))
    write_table(version, f"{prefix}paired_clustered_{tag}.tex", latex_table(
        ["Difference (points)", "Mutants", "Pooled [95\\% CI (mutants)]", "95\\% CI (programs)",
         "Macro [95\\% CI (programs)]", "Programs a/b better (of)"], crows))

    tr = analysis.order_trend(pm, methods)
    write_table(version, f"{prefix}order_trend_{tag}.tex", latex_table(
        ["Method", "Mutants", "pass@1 change per order (points) [95\\% CI]"],
        [[method_label(r.method), r.mutants, f"{r.slope:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}]"]
         for r in tr.itertuples()]))

    if base and budgets:
        rows = []
        for b in BASELINE_BUDGETS:
            at = {k: t[t["job_id"].isin(set(pm["job_id"]))] for k, t in baseline_runs(version, b, benchmark).items()}
            cols = ["arm", "job_id", "seed", "program", "mutation_order", "test_accuracy"]
            pmb = analysis.per_mutant(pd.concat([t[cols] for t in at.values()]), threshold=threshold)
            t = analysis.pass_at_1(pmb).set_index("method")
            rows.append([b, *[cell(t.loc[m]) if m in t.index else "--" for m in base]])
        write_table(version, f"{prefix}baseline_budgets_{tag}.tex",
                    latex_table(["Budget (programs)", *base], rows))

    pass1_by_order_figure(by_order, methods, orders, threshold, version, f"{prefix}pass1_by_order_{tag}.pdf")
    return summary


@paper_style
def pass1_by_order_figure(by_order, methods, orders, threshold, version, name):
    fig, ax = plt.subplots(figsize=size(0.38))
    for i, m in enumerate(methods):
        t = by_order[(by_order["method"] == m) & (by_order["mutation_order"] != "All")]
        x = t["mutation_order"].astype(int) + (i - (len(methods) - 1) / 2) * 0.06
        ax.errorbar(x, t["pass1"], yerr=[t["pass1"] - t["ci_lo"], t["ci_hi"] - t["pass1"]],
                    marker="o", color=color(m, CYCLE[i]), elinewidth=0.9, label=method_label(m))
    ax.set_xticks(orders)
    ax.set_xlabel("Mutation order")
    ax.set_ylabel(f"pass@1 (%)\nrepaired: test accuracy $\\geq$ {threshold:g}")
    ax.set_ylim(0, 100)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside right upper")
    save_figure(fig, version, name)


@click.command()
@click.option("--version", default="v1_tmlr", show_default=True)
@click.option("--benchmark", type=click.Choice(sorted(REPAIR_EXPERIMENT)), default="raspbugs",
              show_default=True, help="tracrbench reads results/<version>/tracrbench_repair (v2 only)")
def main(version, benchmark):
    df = load_runs(version, REPAIR_EXPERIMENT[benchmark])
    if benchmark != "raspbugs":
        v2(df, version, benchmark)
        return
    df = df[df["program"].isin(PROGRAMS)].assign(before=lambda d: before_accuracy(d))
    if df["job_id"].duplicated().any():  # v2: several starts and seeds per mutant
        v2(df, version)
        return
    print(f"{len(df)} mutants of {sorted(df['program'].unique())}")
    table1(df, version)
    table5(df, version)
    histograms(df, "program", list(PROGRAMS), version, "fig3_accuracy_by_program.pdf", ncols=2)
    histograms(df, "mutation_order", sorted(df["mutation_order"].unique()), version,
               "fig7_accuracy_by_order.pdf", ncols=3)


if __name__ == "__main__":
    main()
