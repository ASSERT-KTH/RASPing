"""Tuning tables: the pre-registered learning-rate choice (`config.TuningDesign`, stage
"full"), or a pilot's start x config table and the reference calibration (`config.TuningPilot`).

    python -m rasping.results collect tuning --version v2
    python -m rasping.results collect controls --version v2
    python experiments/tuning/analyze.py --version v2                  # the choice
    python experiments/tuning/analyze.py --version v2 --stage pilot2   # a pilot

The pilot is exploratory: its mutants are tuning mutants, never evaluation mutants.
"""

import click
import pandas as pd

from rasping import tables, tuning
from rasping.config import TUNING, TUNING_PILOT
from rasping.results import load_runs, results_dir


@click.command()
@click.option("--version", default="v2", show_default=True)
@click.option("--stage", default=TUNING.stage, show_default=True, help="runs/tuning/<stage>/")
def main(version, stage):
    runs = load_runs(version, "tuning", with_mutant_info=False)
    runs = runs[runs["run_dir"].str.contains(f"/tuning/{stage}/")]
    if stage == TUNING.stage:
        choice(version, runs)
        return
    sel = runs["cfg_selection"].fillna("val_loss").unique() if "cfg_selection" in runs else ["val_loss"]
    s = tuning.pilot_summary(runs)
    print(f"Tuning {stage}: {len(runs)} runs, {runs['job_id'].nunique()} mutants, selection {list(sel)}\n")
    print(s.to_markdown(index=False, floatfmt=".3f"))
    rows = [[r.init, r.config, r.runs, tables.pct(100 * r.val_pass), tables.pct(100 * r.test_100),
             tables.pct(100 * r.test_99), f"{r.median_epochs:.0f}", tables.pct(100 * r.capped),
             f"{r.median_wall_h:.2f}"] for r in s.itertuples()]
    tables.write_table(version, f"tuning_{stage}_configs.tex", tables.latex_table(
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


def choice(version, runs):
    c = tuning.choose_learning_rates(runs)
    print(f"Tuning ({TUNING.stage}): {len(runs)} runs, {runs['job_id'].nunique()} mutants. "
          "The choice uses validation only; test columns are reported, never used.\n")
    print(c.to_markdown(index=False))
    for r in c[c["chosen"]].itertuples():
        print(f"chosen: {r.init} lr={r.learning_rate:g}")
    top = max(TUNING.learning_rates)
    at_top = sorted(c[c["chosen"] & (c["learning_rate"] == top)]["init"])
    nxt = tuning.next_extension(c)
    if nxt is not None:
        print(f"\nEdge rule (F58): {at_top} chose the largest rate {top:g}; add lr {nxt:g} to "
              "TuningDesign.learning_rates for every start and run it before choosing.")
    elif at_top:
        print(f"\nEdge rule (F58): {at_top} chose the largest rate {top:g} and no extension is "
              "left; the choice stands, at the edge.")
    else:
        print("\nEdge rule (F58): no start chose the largest rate; the search is done.")
    rows = [[r.init, f"{r.learning_rate:g}", r.runs, r.val_100, r.val_99, f"{r.median_epochs:.0f}",
             r.test_100, r.test_99, "yes" if r.chosen else ""] for r in c.itertuples()]
    tables.write_table(version, "tuning_choice.tex", tables.latex_table(
        ["start", "lr", "mutants", r"val 100\%", r"val 99\%", "epochs", r"test 100\%", r"test 99\%", "chosen"],
        rows))


if __name__ == "__main__":
    main()
