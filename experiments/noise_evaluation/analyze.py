"""Results of the noisy starts' evaluation (`config.NoiseEvaluationDesign`, F64).

    python -m rasping.results collect noise_evaluation_interpbench --version v2
    python experiments/noise_evaluation/analyze.py --version v2 --benchmark interpbench

Joins the tuned evaluation's runs of the same mutants and seeds (compiled, rescaled, xavier;
`experiments/evaluation/analyze.py`) and the tuned GP if collected; all must be complete. Writes
per threshold `noise_eval_<benchmark>_{summary,paired,per_program,per_order,by_pilot}.csv` and prints the
registered rule (`NoiseEvaluationDesign`): every mixed start beats rescaled and xavier at 1.0,
by the mutant-level CI with no program against on RaspBugs (confirmatory), by the
program-clustered CI on InterpBench (secondary); TracrBench is descriptive, with no rule.
Once all three benchmarks are analysed, `experiments/noise_evaluation/plot.py` draws the sweep
figure from the summaries.
"""

import importlib.util

import click
import pandas as pd

from rasping import analysis, tuning
from rasping.config import EVALUATION, NOISE_EVALUATION, NOISE_PILOT, REPO_ROOT, THRESHOLDS
from rasping.results import load_runs, results_dir
from rasping.tables import artifact_path

_spec = importlib.util.spec_from_file_location("evaluation_analyze", REPO_ROOT / "experiments/evaluation/analyze.py")
evaluation_analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation_analyze)
_spec = importlib.util.spec_from_file_location("noise_evaluation_launch",
                                               REPO_ROOT / "experiments/noise_evaluation/launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)

COLS = evaluation_analyze.COLS


def noise_runs(df: pd.DataFrame, benchmark: str, design=NOISE_EVALUATION) -> pd.DataFrame:
    """The design's runs of the evaluation mutants, checked complete; arm = start."""
    ids = [m.job_id for m in tuning.evaluation_mutants(benchmark)]
    lrs = {s: c.learning_rate for s, c in launch.start_configs(design)}
    keep = (df["job_id"].isin(ids) & df["seed"].isin(design.seeds)
            & (df["cfg_selection"] == design.selection) & (df["logit_scale"] == design.logit_scale)
            & (df["adam_eps"] == design.adam_eps)
            & pd.Series([abs(lr - lrs.get(i, -1)) <= 1e-12 * lr for i, lr in zip(df["init"], df["cfg_learning_rate"])],
                        index=df.index, dtype=bool))
    out = df[keep].assign(arm=lambda d: d["init"])
    analysis.check_complete(out, ids, design.starts(), list(design.seeds))
    return out


def tables(runs: pd.DataFrame, threshold: float, design=NOISE_EVALUATION):
    """Summary per arm, each mixed start minus each reference (and GP if present), per-program
    and per-order pass@1 (%)."""
    arms = list(dict.fromkeys(runs["arm"]))
    mixed = design.starts()
    others = [a for a in arms if a not in mixed]
    pm = analysis.per_mutant(runs, threshold=threshold)
    summary = analysis.pass_at_1_summary(pm, methods=arms).assign(threshold=threshold)
    paired = pd.DataFrame([analysis.paired_difference_clustered(pm, a, b) for a in mixed for b in others]
                          ).assign(threshold=threshold)
    per_program = (pm.pivot_table(index="program", columns="method", values="pass1", aggfunc="mean")[arms] * 100
                   ).round(1).assign(threshold=threshold)
    per_order = (pm.pivot_table(index="mutation_order", columns="method", values="pass1", aggfunc="mean")[arms] * 100
                 ).round(1).assign(threshold=threshold)
    return summary, paired, per_program, per_order


def by_pilot(runs: pd.DataFrame, benchmark: str, threshold: float) -> pd.DataFrame:
    """pass@1 (%) per arm over the noise pilot's programs (chosen because these same reference
    runs fell short on them, F63) and over the other programs: the regression-to-the-mean
    caveat of F64, as a sensitivity split. Index pilot/other; a `mutants` column."""
    pilot = {p for b, p in NOISE_PILOT.programs if b == benchmark}
    arms = list(dict.fromkeys(runs["arm"]))
    pm = analysis.per_mutant(runs, threshold=threshold)
    pm = pm.assign(group=pm["program"].isin(pilot).map({True: "pilot", False: "other"}))
    out = (pm.pivot_table(index="group", columns="method", values="pass1", aggfunc="mean")[arms] * 100).round(1)
    n = pm.groupby("group")["job_id"].nunique().rename("mutants")
    return out.join(n).reindex([g for g in ("pilot", "other") if g in out.index])[["mutants", *arms]]


def rule(paired: pd.DataFrame, benchmark: str, design=NOISE_EVALUATION) -> bool | None:
    """The registered rule at threshold 1.0, over every mixed start minus every GBPR reference:
    on the confirmatory benchmark (RaspBugs, 4 programs) the mutant-level CI above zero and no
    program favouring the reference; on InterpBench the program-clustered CI above zero. None on
    a descriptive benchmark (TracrBench, added by the Jan 1 amendment), which has no rule."""
    if benchmark in design.descriptive:
        return None
    p = paired[(paired["threshold"] == 1.0) & paired["a"].isin(design.starts()) & paired["b"].isin(design.references)]
    if len(p) != len(design.starts()) * len(design.references):
        raise ValueError(f"rule needs {len(design.starts()) * len(design.references)} comparisons, got {len(p)}")
    if benchmark == design.confirmatory:
        return bool(((p["ci_lo"] > 0) & (p["programs_b_better"] == 0)).all())
    return bool((p["cl_lo"] > 0).all())


@click.command()
@click.option("--version", default="v2", show_default=True)
@click.option("--benchmark", type=click.Choice(NOISE_EVALUATION.benchmarks), required=True)
def main(version, benchmark):
    noise = noise_runs(load_runs(version, NOISE_EVALUATION.experiment(benchmark)), benchmark)
    ref = evaluation_analyze.evaluation_runs(load_runs(version, EVALUATION.experiment(benchmark)), benchmark)
    parts = [ref[COLS], noise[COLS]]
    gp_path = results_dir(version, f"gp_evaluation_{benchmark}") / "runs.csv"
    if gp_path.exists():
        parts.append(evaluation_analyze.gp_runs(pd.read_csv(gp_path), benchmark)[COLS])
    runs = pd.concat(parts, ignore_index=True)
    print(f"noise evaluation {benchmark}: {noise['job_id'].nunique()} mutants of {noise['program'].nunique()} "
          f"programs; starts {dict(NOISE_EVALUATION.learning_rates)}, seeds {list(NOISE_EVALUATION.seeds)}; "
          f"arms {list(dict.fromkeys(runs['arm']))}")
    out = {"summary": [], "paired": [], "per_program": [], "per_order": []}
    for th in THRESHOLDS:
        for k, v in zip(out, tables(runs, th)):
            out[k].append(v)
        print(f"\nthreshold {th:.2f}")
        print(out["summary"][-1][["method", "pass1", "ci_lo", "ci_hi", "cl_lo", "cl_hi"]]
              .to_markdown(index=False, floatfmt=".1f"))
        print(out["paired"][-1][["a", "b", "diff", "ci_lo", "ci_hi", "cl_lo", "cl_hi", "programs_a_better",
                                 "programs_b_better"]].to_markdown(index=False, floatfmt=".1f"))
    paired = pd.concat(out["paired"])
    if benchmark in NOISE_EVALUATION.descriptive:
        print(f"\n{benchmark} is descriptive (F64 amendment, Jan 1, 2027): no registered rule")
    else:
        role = "confirmatory" if benchmark == NOISE_EVALUATION.confirmatory else "secondary"
        print(f"\nregistered rule (F64), noise helps on {benchmark} ({role}): {rule(paired, benchmark)}")
    for k, v in out.items():
        pd.concat(v).to_csv(artifact_path(version, "tables", f"noise_eval_{benchmark}_{k}.csv"),
                            index=k in ("per_program", "per_order"), float_format="%.3f")
    bp = pd.concat([by_pilot(runs, benchmark, th).assign(threshold=th) for th in THRESHOLDS])
    bp.to_csv(artifact_path(version, "tables", f"noise_eval_{benchmark}_by_pilot.csv"), float_format="%.3f")
    print("\npilot-selected programs (F63) vs the rest, pass@1 at 1.0 (F64 caveat):")
    print(bp[bp["threshold"] == 1.0].drop(columns="threshold").to_markdown(floatfmt=".1f"))
    i = THRESHOLDS.index(1.0)
    print("\nper program at 1.0:")
    print(out["per_program"][i].drop(columns="threshold").to_markdown(floatfmt=".0f"))
    print("\nper order at 1.0:")
    print(out["per_order"][i].drop(columns="threshold").to_markdown(floatfmt=".1f"))


if __name__ == "__main__":
    main()
