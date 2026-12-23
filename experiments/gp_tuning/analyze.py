"""The pre-registered GP choice (`config.GPTuningDesign`): collects the GP tuning records into
`results/<version>/gp_tuning/runs.csv`, prints the (population, tournament) table, the choice
and the edge rule, and writes `gp_tuning_choice.tex`.

    python experiments/gp_tuning/analyze.py --version v2
"""

import json

import click
import pandas as pd

from rasping import tables, tuning
from rasping.baselines import records
from rasping.config import GP_TUNING, RUNS_DIR
from rasping.results import results_dir

FIELDS = ("population_size", "tournament_k", "eval_timeout", "val_acc", "val_error", "mem_limit_gb")


def collect(design=GP_TUNING) -> pd.DataFrame:
    rows = []
    for fp in sorted((RUNS_DIR / "gp_tuning" / design.stage).glob("gp_*/*.json")):
        rec = json.loads(fp.read_text())
        rows.append({**records.run_row(rec, "gp", rec["budget"]), **{f: rec.get(f) for f in FIELDS},
                     "record": str(fp.relative_to(RUNS_DIR))})
    return pd.DataFrame(rows)


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    runs = collect()
    out = results_dir(version, "gp_tuning")
    records.write_csv(runs, out / "runs.csv")
    print(f"GP tuning ({GP_TUNING.stage}): {len(runs)} runs, {runs['job_id'].nunique()} mutants -> {out}. "
          "The choice uses validation only; test columns are reported, never used.\n")
    c = tuning.choose_gp(runs)
    print(c.to_markdown(index=False))
    r = c[c["chosen"]].iloc[0]
    print(f"\nchosen: population {r.population_size}, tournament {r.tournament_k}")
    ext = tuning.next_gp_extension(c)
    print(f"edge rule: add {ext} and rerun the choice" if ext else "edge rule: the search is done")
    at = [n for n, v, grid in (("population", r.population_size, GP_TUNING.population_sizes),
                               ("tournament", r.tournament_k, GP_TUNING.tournament_ks)) if v in (min(grid), max(grid))]
    if not ext and at:
        print(f"note: the choice is at the edge of the grid in {', '.join(at)}; report it as such")
    rows = [[x.population_size, x.tournament_k, x.val_100, x.val_99, f"{x.median_programs:.0f}",
             x.test_100, x.test_99, "*" if x.chosen else ""] for x in c.itertuples()]
    tables.write_table(version, "gp_tuning_choice.tex", tables.latex_table(
        ["population", "tournament", r"val 100\%", r"val $\geq$99\%", "programs", r"test 100\%",
         r"test $\geq$99\%", "chosen"], rows))


if __name__ == "__main__":
    main()
