"""Collect the tuned GP evaluation records into `results/<version>/gp_evaluation_<benchmark>/runs.csv`
(one row per mutant and seed; `rasping.baselines.records.run_row` plus the GP settings).

    python experiments/gp_evaluation/collect.py --benchmark tracrbench --version v2
"""

import json

import click
import pandas as pd

from rasping.baselines import records
from rasping.config import EVALUATION, RUNS_DIR
from rasping.results import results_dir

FIELDS = ("population_size", "tournament_k", "eval_timeout", "val_acc", "val_error", "mem_limit_gb")


def collect(benchmark: str) -> pd.DataFrame:
    rows = []
    for fp in sorted((RUNS_DIR / f"gp_evaluation_{benchmark}").glob("gp_*/*.json")):
        rec = json.loads(fp.read_text())
        rows.append({**records.run_row(rec, "gp", rec["budget"]), **{f: rec.get(f) for f in FIELDS},
                     "record": str(fp.relative_to(RUNS_DIR))})
    return pd.DataFrame(rows)


@click.command()
@click.option("--benchmark", type=click.Choice(EVALUATION.benchmarks), required=True)
@click.option("--version", default="v2", show_default=True)
def main(benchmark, version):
    runs = collect(benchmark)
    out = results_dir(version, f"gp_evaluation_{benchmark}") / "runs.csv"
    records.write_csv(runs, out)
    print(f"{len(runs)} GP runs -> {out}")


if __name__ == "__main__":
    main()
