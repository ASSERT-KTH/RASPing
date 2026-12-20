"""Tuning pilot tables: per start x config, and the reference calibration (`config.TuningPilot`).

    python -m rasping.results collect tuning --version v2
    python -m rasping.results collect controls --version v2
    python experiments/tuning/analyze.py --version v2

The pilot is exploratory: its mutants are tuning mutants, never evaluation mutants.
"""

import click
import pandas as pd

from rasping import tables, tuning
from rasping.results import load_runs, results_dir


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    runs = load_runs(version, "tuning", with_mutant_info=False)
    runs = runs[runs["run_dir"].str.contains("/tuning/pilot/")]
    s = tuning.pilot_summary(runs)
    print(f"Tuning pilot: {len(runs)} runs, {runs['job_id'].nunique()} mutants\n")
    print(s.to_markdown(index=False, floatfmt=".3f"))
    rows = [[r.init, r.config, r.runs, tables.pct(100 * r.val_pass), tables.pct(100 * r.test_100),
             tables.pct(100 * r.test_99), f"{r.median_epochs:.0f}", tables.pct(100 * r.capped),
             f"{r.median_wall_h:.2f}"] for r in s.itertuples()]
    tables.write_table(version, "tuning_pilot_configs.tex", tables.latex_table(
        ["start", "config", "runs", "val pass", "test 100", "test 99", "epochs", "capped", "wall h"], rows))

    ctl = results_dir(version, "controls")
    if (ctl / "runs.csv").exists():
        c = load_runs(version, "controls", with_mutant_info=False)
        c = c[c["run_dir"].str.contains("/controls/calibration/")]
        vc = pd.read_csv(ctl / "val_curves.csv.gz")
        cal = tuning.calibration_survival(c, vc)
        print(f"\nCalibration: {c['job_id'].nunique()} references x {c['seed'].nunique()} seeds\n")
        print(cal.to_markdown(index=False))
        rows = [[f"{r.logit_scale:g}", f"{r.adam_eps:g}", r.runs, r.survive, r.test_100,
                 f"{r.median_epochs:.0f}"] for r in cal.itertuples()]
        tables.write_table(version, "tuning_pilot_calibration.tex", tables.latex_table(
            ["T", "eps", "runs", "stay correct", r"test 100\%", "epochs"], rows))


if __name__ == "__main__":
    main()
