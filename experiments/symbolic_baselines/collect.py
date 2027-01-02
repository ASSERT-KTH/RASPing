"""Collect symbolic-baseline result records into tidy tables (the v1 schema).

    runs/symbolic_baselines/<method>_budget<B>/*.json
        -> results/<version>/symbolic_baselines/<method>_budget<B>_runs.csv
           results/<version>/symbolic_baselines/<method>_budget<B>_history.csv.gz
(`symbolic_baselines_tracrbench/` with `--benchmark tracrbench`)

Columns and row order match `results/v1_tmlr/symbolic_baselines/` (see
`rasping.baselines.records`).

    python experiments/symbolic_baselines/collect.py --version v2 [--method gp] [--budget 5000]
"""

from __future__ import annotations

from pathlib import Path

import click

from rasping.baselines import METHODS, experiment, records, run_dir
from rasping.benchmarks import BENCHMARKS
from rasping.config import BASELINE_BUDGET, EVALUATION, RUNS_DIR
from rasping.results import results_dir

#: record fields kept with --evaluation (run_row drops them)
EVALUATION_FIELDS = ("eval_timeout", "max_depth", "val_acc", "val_error", "mem_limit_gb")


@click.command()
@click.option("--version", default=None, help="Results version, e.g. v2 (-> results/<version>/)")
@click.option("--benchmark", type=click.Choice(sorted(BENCHMARKS)), default="raspbugs", show_default=True)
@click.option("--method", type=click.Choice(METHODS), default=None,
              help="Collect only this method [default: all]")
@click.option("--budget", type=int, default=BASELINE_BUDGET, show_default=True)
@click.option("--runs-dir", type=click.Path(path_type=Path), default=RUNS_DIR, show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), default=None,
              help="Write the tables here instead of results/<version>/symbolic_baselines")
@click.option("--evaluation", is_flag=True,
              help="BFS of the tuned evaluation (F67): write results/<version>/bfs_evaluation_<benchmark>/ and keep "
                   "the record fields its analysis checks (EVALUATION_FIELDS)")
def main(version, benchmark, method, budget, runs_dir, out_dir, evaluation):
    if evaluation:
        if method != "bfs" or budget != EVALUATION.bfs_budget:
            raise click.UsageError(f"--evaluation collects --method bfs at --budget {EVALUATION.bfs_budget}")
        if out_dir is None and version is not None:
            out_dir = results_dir(version, f"bfs_evaluation_{benchmark}")
    if out_dir is None:
        if version is None:
            raise click.UsageError("give --version (or --out-dir)")
        out_dir = results_dir(version, experiment(benchmark))
    for m in [method] if method else METHODS:
        src = run_dir(m, budget, runs_dir, benchmark)
        if not src.is_dir():
            print(f"skip {m}: no records in {src}")
            continue
        recs = records.load_records(src)
        runs, hist = records.tables(recs, m, budget)
        if evaluation:  # the killed-worker rule needs the memory limit of each run (F37)
            runs = runs.assign(**{f: [r.get(f) for r in recs] for f in EVALUATION_FIELDS})
        runs_path, hist_path = records.table_paths(out_dir, m, budget)
        records.write_csv(runs, runs_path)
        records.write_csv(hist, hist_path)
        print(f"{m}: {len(runs)} runs, {len(hist)} history rows -> {runs_path.parent}")


if __name__ == "__main__":
    main()
