"""Tuned evaluation results (`config.EvaluationDesign`, F61).

    python -m rasping.results collect evaluation_tracrbench --version v2
    python experiments/evaluation/analyze.py --version v2 --benchmark tracrbench

Reads results/<version>/evaluation_<benchmark>/runs.csv. The runs must be complete: every
evaluation mutant (`tuning.evaluation_mutants`) has every start x seed. Writes the main
repair tables (`experiments/main_repair/analyze.py: v2_tables`) under the prefix
`eval_<benchmark>_`, at each threshold in `config.THRESHOLDS`.

The tuned GP (`experiments/gp_evaluation/`, `results/<version>/gp_evaluation_<benchmark>/runs.csv`)
joins as method "GP" once complete: one record per evaluation mutant and seed at the tuned
setting; a run with a worker killed below `GPTuningDesign.kill_limit_gb` must be rerun first.

Context, not a registered comparison: on the evaluation mutants that also have the untuned v2
runs (every start at lr 1e-4, seeds 0-2; `results/<version>/<benchmark>_repair`), pass@1 of each
start tuned vs untuned, paired by mutant (`eval_<benchmark>_tuned_vs_untuned.csv`).

RaspBugs only: the same tables without the init pilot's mutants (`tuning.init_pilot_ids`, F61),
under the prefix `eval_raspbugs_nopilot_`.
"""

import importlib.util

import click
import pandas as pd

from rasping import analysis, tuning
from rasping.benchmarks import REPAIR_EXPERIMENT
from rasping.config import EVALUATION, GP_TUNING, REPO_ROOT, THRESHOLDS, V2_SEEDS
from rasping.results import load_runs, results_dir
from rasping.tables import artifact_path

_spec = importlib.util.spec_from_file_location("main_repair_analyze", REPO_ROOT / "experiments/main_repair/analyze.py")
main_repair = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main_repair)

COLS = ["arm", "job_id", "seed", "program", "mutation_order", "test_accuracy"]
STARTS = [s for s, _ in EVALUATION.learning_rates]


def evaluation_runs(df: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """The design's runs of the evaluation mutants, checked complete; arm = start."""
    ids = [m.job_id for m in tuning.evaluation_mutants(benchmark)]
    lrs = dict(EVALUATION.learning_rates)
    keep = (df["job_id"].isin(ids) & df["seed"].isin(EVALUATION.seeds)
            & (df["cfg_selection"] == EVALUATION.selection) & (df["logit_scale"] == EVALUATION.logit_scale)
            & (df["adam_eps"] == EVALUATION.adam_eps)
            & [abs(lr - lrs.get(i, -1)) <= 1e-12 * lr for i, lr in zip(df["init"], df["cfg_learning_rate"])])
    out = df[keep].assign(arm=lambda d: d["init"])
    analysis.check_complete(out, ids, STARTS, list(EVALUATION.seeds))
    return out


def gp_runs(df: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """The tuned GP's records of the evaluation mutants (arm "GP"), checked complete."""
    from rasping.results import mutant_table

    ids = [m.job_id for m in tuning.evaluation_mutants(benchmark)]
    p, k = EVALUATION.gp_setting
    d = df[df["job_id"].isin(ids) & df["seed"].isin(EVALUATION.seeds) & (df["population_size"] == p)
           & (df["tournament_k"] == k) & (df["budget"] == GP_TUNING.budget)
           & (df["eval_timeout"] == GP_TUNING.eval_timeout)]
    mem = d["mem_limit_gb"].astype(float) if "mem_limit_gb" in d else pd.Series(float("nan"), index=d.index)
    killed = (d["num_killed"].fillna(0) > 0) & ~(mem >= GP_TUNING.kill_limit_gb)
    if killed.any():
        raise ValueError(f"{killed.sum()} GP runs had workers killed below {GP_TUNING.kill_limit_gb} GB (F37); "
                         f"rerun them: experiments/gp_evaluation/launch.py --benchmark {benchmark} --rerun-killed "
                         f"--mem-gb {GP_TUNING.kill_limit_gb}\n{d.loc[killed, ['job_id', 'seed']]}")
    d = d.drop(columns=[c for c in ("program", "mutation_order") if c in d]).merge(
        mutant_table()[["job_id", "program", "mutation_order"]], on="job_id")
    d = d.assign(arm="GP", test_accuracy=d["test_acc"])
    analysis.check_complete(d, ids, ["GP"], list(EVALUATION.seeds))
    return d


def bfs_experiment(benchmark: str) -> str:
    """results/<version>/<this>/: BFS's records of the evaluation mutants (F67), collected with
    `experiments/symbolic_baselines/collect.py --method bfs --benchmark <b> --out-dir ...`."""
    return f"bfs_evaluation_{benchmark}"


def bfs_runs(df: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """BFS's records of the evaluation mutants (arm "BFS", one deterministic run each, seed 0),
    at `EvaluationDesign.bfs_budget`, checked complete and free of workers killed below GP's
    memory limit (the same rule as GP, F37)."""
    from rasping.results import mutant_table

    ids = [m.job_id for m in tuning.evaluation_mutants(benchmark)]
    d = df[df["job_id"].isin(ids) & (df["budget"] == EVALUATION.bfs_budget)]
    if d["job_id"].duplicated().any():
        raise ValueError(f"{benchmark}: several BFS records for {d.loc[d['job_id'].duplicated(), 'job_id'].tolist()[:5]}")
    mem = d["mem_limit_gb"].astype(float) if "mem_limit_gb" in d else pd.Series(float("nan"), index=d.index)
    killed = (d["num_killed"].fillna(0) > 0) & ~(mem >= GP_TUNING.kill_limit_gb)
    if killed.any():
        raise ValueError(f"{killed.sum()} BFS runs had workers killed below {GP_TUNING.kill_limit_gb} GB (F37); "
                         f"rerun them with --mem-gb {GP_TUNING.kill_limit_gb}\n{d.loc[killed, 'job_id'].tolist()}")
    d = d.drop(columns=[c for c in ("program", "mutation_order") if c in d]).merge(
        mutant_table()[["job_id", "program", "mutation_order"]], on="job_id")
    d = d.assign(arm="BFS", seed=0, test_accuracy=d["test_acc"])
    analysis.check_complete(d, ids, ["BFS"], [0])
    return d


def tuned_vs_untuned(ev: pd.DataFrame, untuned: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per start: pass@1 tuned and untuned on the mutants complete in both, and the paired
    difference with CIs over mutants and over programs."""
    u = untuned[untuned["seed"].isin(V2_SEEDS) & untuned["init"].isin(STARTS)
                & untuned["job_id"].isin(set(ev["job_id"]))].assign(arm=lambda d: d["init"] + " untuned")
    n = u.groupby("job_id")[["init", "seed"]].apply(lambda g: len(set(zip(g["init"], g["seed"]))))
    both = set(n[n == len(STARTS) * len(V2_SEEDS)].index)
    pm = analysis.per_mutant(pd.concat([ev[COLS], u[COLS]])[lambda d: d["job_id"].isin(both)], threshold=threshold)
    rows = []
    for s in STARTS:
        c = analysis.paired_difference_clustered(pm, s, f"{s} untuned")
        p = analysis.pass_at_1(pm, methods=[s, f"{s} untuned"]).set_index("method")["pass1"]
        rows.append({"start": s, "threshold": threshold, "mutants": c["mutants"], "programs": c["programs"],
                     "tuned": p[s], "untuned": p[f"{s} untuned"], **{k: c[k] for k in
                     ("diff", "ci_lo", "ci_hi", "cl_lo", "cl_hi", "programs_a_better", "programs_b_better")}})
    return pd.DataFrame(rows)


def write_tables(ev, base, version, benchmark, prefix, group_of, group_keys):
    """The main repair tables of these runs at each threshold, and `<prefix>summary.csv`."""
    summaries = []
    for threshold in THRESHOLDS:
        pm = analysis.per_mutant(pd.concat([ev[COLS], *[b[COLS] for b in base.values()]]), threshold=threshold)
        pm["group"] = pm["program"].map(group_of)
        summaries.append(main_repair.v2_tables(pm, version, benchmark, prefix, STARTS, STARTS + list(base), base,
                                               group_keys, threshold, budgets=False).assign(threshold=threshold))
    pd.concat(summaries).to_csv(artifact_path(version, "tables", f"{prefix}summary.csv"), index=False,
                                float_format="%.3f")


@click.command()
@click.option("--version", default="v2", show_default=True)
@click.option("--benchmark", type=click.Choice(EVALUATION.benchmarks), required=True)
def main(version, benchmark):
    ev = evaluation_runs(load_runs(version, EVALUATION.experiment(benchmark)), benchmark)
    prefix = f"eval_{benchmark}_"
    gp_path = results_dir(version, f"gp_evaluation_{benchmark}") / "runs.csv"
    base = {"GP": gp_runs(pd.read_csv(gp_path), benchmark)} if gp_path.exists() else {}
    if not base:
        print(f"no tuned GP runs yet ({gp_path}); GBPR starts only")
    group_of, group_keys = main_repair.groups(benchmark)
    print(f"evaluation {benchmark}: {ev['job_id'].nunique()} mutants of {ev['program'].nunique()} programs; "
          f"starts {dict(EVALUATION.learning_rates)}, seeds {list(EVALUATION.seeds)}")
    write_tables(ev, base, version, benchmark, prefix, group_of, group_keys)
    if benchmark == "raspbugs":
        pilot = tuning.init_pilot_ids()
        print(f"\nsensitivity: without the {len(set(ev['job_id']) & pilot)} init-pilot mutants (F61)")
        write_tables(ev[~ev["job_id"].isin(pilot)], {k: b[~b["job_id"].isin(pilot)] for k, b in base.items()},
                     version, benchmark, f"eval_{benchmark}_nopilot_", group_of, group_keys)

    if (results_dir(version, REPAIR_EXPERIMENT[benchmark]) / "runs.csv").exists():
        untuned = load_runs(version, REPAIR_EXPERIMENT[benchmark])
        t = pd.concat([tuned_vs_untuned(ev, untuned, th) for th in THRESHOLDS])
        print("\ntuned (seeds 1-3) vs untuned (lr 1e-4, seeds 0-2), paired on the mutants with both:")
        print(t.to_markdown(index=False, floatfmt=[".2f" if c == "threshold" else ".1f" for c in t.columns]))
        t.to_csv(artifact_path(version, "tables", f"{prefix}tuned_vs_untuned.csv"), index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
