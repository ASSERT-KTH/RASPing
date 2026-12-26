"""Noise pilot results (`config.NoisePilot`, F63): does a noisy start, `mixed:<a>`, beat the tuned
rescaled and xavier starts on development mutants of the programs where they fall short?

    python -m rasping.results collect noise_pilot --version v2
    python experiments/noise_pilot/analyze.py --version v2

Checks every dev mutant x arm x seed is present, then writes per threshold
`noise_pilot_summary.csv` (pass@1 per arm, mutant and program CIs), `noise_pilot_paired.csv`
(each mixed arm minus each reference, paired by mutant) and `noise_pilot_per_program.csv`.
"""

import importlib.util

import click
import pandas as pd

from rasping import analysis
from rasping.config import NOISE_PILOT, REPO_ROOT, THRESHOLDS
from rasping.results import load_runs
from rasping.tables import artifact_path

_spec = importlib.util.spec_from_file_location("noise_pilot_launch", REPO_ROOT / "experiments/noise_pilot/launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)


def arm_name(init: str, lr: float) -> str:
    return f"{init}@{lr:g}"


def pilot_runs(df: pd.DataFrame, design=NOISE_PILOT) -> pd.DataFrame:
    """The design's runs of the dev mutants (arm = init@lr, with program and mutation order),
    checked complete."""
    ms = launch.dev_mutants(design)
    meta = pd.DataFrame({"job_id": [m.job_id for m in ms], "program": [m.program for m in ms],
                         "mutation_order": [m.mutation_order for m in ms],
                         "benchmark": [m.benchmark for m in ms]})
    arms = {(init, lr) for init, lr in design.arms()}
    keep = (df["job_id"].isin(meta["job_id"]) & df["seed"].isin(design.seeds)
            & (df["cfg_selection"] == design.selection) & (df["logit_scale"] == design.logit_scale)
            & (df["adam_eps"] == design.adam_eps)
            & pd.Series([any(i == a and abs(lr - b) <= 1e-12 * b for a, b in arms)
                         for i, lr in zip(df["init"], df["cfg_learning_rate"])], index=df.index))
    d = df[keep].drop(columns=[c for c in ("program", "mutation_order", "benchmark") if c in df]).merge(meta, on="job_id")
    d = d.assign(arm=[arm_name(i, lr) for i, lr in zip(d["init"], d["cfg_learning_rate"])])
    analysis.check_complete(d, list(meta["job_id"]), [arm_name(*a) for a in design.arms()], list(design.seeds))
    return d


def tables(runs: pd.DataFrame, threshold: float, design=NOISE_PILOT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    arms = [arm_name(*a) for a in design.arms()]
    refs = [arm_name(*r) for r in design.references]
    pm = analysis.per_mutant(runs, threshold=threshold)
    summary = analysis.pass_at_1_summary(pm, methods=arms).assign(threshold=threshold)
    paired = pd.DataFrame([analysis.paired_difference_clustered(pm, a, r)
                           for a in arms if a not in refs for r in refs]).assign(threshold=threshold)
    per_program = (pm.pivot_table(index="program", columns="method", values="pass1", aggfunc="mean")[arms] * 100
                   ).round(1).assign(threshold=threshold)
    return summary, paired, per_program


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    runs = pilot_runs(load_runs(version, NOISE_PILOT.experiment, with_mutant_info=False))
    print(f"noise pilot: {runs['job_id'].nunique()} dev mutants of {runs['program'].nunique()} programs, "
          f"{runs['arm'].nunique()} arms, seeds {sorted(runs['seed'].unique())}")
    out = {"summary": [], "paired": [], "per_program": []}
    for th in THRESHOLDS:
        s, p, pp = tables(runs, th)
        out["summary"].append(s)
        out["paired"].append(p)
        out["per_program"].append(pp)
        print(f"\nthreshold {th:.2f}")
        print(s[["method", "pass1", "ci_lo", "ci_hi", "cl_lo", "cl_hi"]].to_markdown(index=False, floatfmt=".1f"))
        print(p[["a", "b", "diff", "ci_lo", "ci_hi", "cl_lo", "cl_hi", "programs_a_better", "programs_b_better"]]
              .to_markdown(index=False, floatfmt=".1f"))
    for k, v in out.items():
        pd.concat(v).to_csv(artifact_path(version, "tables", f"noise_pilot_{k}.csv"), index=k == "per_program",
                            float_format="%.3f")
    print("\nper program at 1.0:")
    print(out["per_program"][THRESHOLDS.index(1.0)].drop(columns="threshold").to_markdown(floatfmt=".0f"))


if __name__ == "__main__":
    main()
