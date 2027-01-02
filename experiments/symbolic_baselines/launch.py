"""Submit one symbolic-baseline job (GP or BFS) per mutant of a benchmark (CPU jobs).

Each job runs `experiments/symbolic_baselines/run.py` and writes
`runs/symbolic_baselines/<method>_budget<B>/<job_id>.json`; mutants whose record already
exists are skipped, so re-running the launcher resubmits only missing jobs. Collect the
records into tables with `experiments/symbolic_baselines/collect.py`.

    python experiments/symbolic_baselines/launch.py --method gp     # v2: budget 5,000
    python experiments/symbolic_baselines/launch.py --method bfs

BFS in the tuned evaluation (`EvaluationDesign.bfs_budget`; F67): the benchmark's evaluation
mutants only (BFS is deterministic: one run per mutant; the longest TracrBench runs took 16 h):

    python experiments/symbolic_baselines/launch.py --method bfs --benchmark interpbench \
        --evaluation --timeout-hours 24 --partition berzelius-cpu

Budget calibration on the init pilot's sample (25 per program, stratified by order):

    python experiments/symbolic_baselines/launch.py --method bfs --budget 5000 \
        --n-per-program 25 --pre-f59-sample --timeout-hours 24 --partition <cpu partition>

On the 847 benchmark mutants, v1 at budget 1,000 took at most 3.5 h per run (median
0.7 h GP, 0.9 h BFS) and 664 / 891 CPU-hours in total. A run's record is written only when
it finishes, so set --timeout-hours above the longest expected run.

Memory: candidates are evaluated in forked workers, and a worker the OOM killer stops is
counted as `num_killed`, not as a failed candidate (F37). The launcher requests --mem-gb
(32 GB). In the budget-5000 calibration, 199 of 200 jobs peaked below 4.1 GB, but one GP job
had 8 workers killed under the 1-CPU default of 7.9 GB, and its rerun with 32 GB peaked at
18.5 GB. A record with num_killed > 0 should be rerun with more memory.

The v1 (TMLR) runs in `results/v1_tmlr/symbolic_baselines/` covered the 1,466 v1 mutants
(Dyck programs included), with BFS limited to depth = mutation order (F3, since fixed).
The budget-500 tables in `results/v1_tmlr/spec_size/` came from an earlier round over a
different, unrecorded set of mutants (1,691 GP / 1,760 BFS records).
"""

from __future__ import annotations

import sys

import click

from rasping import cluster
from rasping.baselines import METHODS, experiment, run_dir
from rasping.benchmarks import BENCHMARKS
from rasping.config import BASELINE_BUDGET

RUN_SCRIPT = "experiments/symbolic_baselines/run.py"


def move_killed(out, ids: set, limit_gb: int, dry_run: bool = False) -> list[str]:
    """Move the records of `ids` in `out` with a worker killed below `limit_gb` (or an unrecorded
    limit) to `out/killed/`; return their job ids."""
    import json
    import shutil

    moved = []
    for j in sorted(ids):
        fp = out / f"{j}.json"
        if not fp.exists():
            continue
        rec = json.loads(fp.read_text())
        if rec.get("num_killed", 0) > 0 and not (rec.get("mem_limit_gb") or 0) >= limit_gb:
            moved.append(j)
            if not dry_run:
                (out / "killed").mkdir(exist_ok=True)
                shutil.move(str(fp), str(out / "killed" / fp.name))
    return moved


@click.command()
@click.option("--method", type=click.Choice(METHODS), required=True)
@click.option("--benchmark", type=click.Choice(sorted(BENCHMARKS)), default="raspbugs", show_default=True)
@click.option("--budget", type=int, default=BASELINE_BUDGET, show_default=True)
@click.option("--n-per-program", type=int, default=None,
              help="Only a stratified sample of this many mutants per program (Benchmark.stratified_sample)")
@click.option("--sample-seed", type=int, default=0, show_default=True)
@click.option("--evaluation", is_flag=True,
              help="BFS of the tuned evaluation (F67): only its mutants (tuning.evaluation_mutants), at "
                   "EvaluationDesign.bfs_budget")
@click.option("--rerun-killed", is_flag=True,
              help="With --evaluation: move aside records with a worker killed below GP's memory limit (F37) to "
                   "<run dir>/killed/ and rerun them; needs --mem-gb >= that limit")
@click.option("--pre-f59-sample", is_flag=True,
              help="Draw --n-per-program from the manifest before the distinct-mutant rule (F59), as the "
                   "init pilot's sample (the budget calibration) was drawn")
@click.option("--timeout-hours", type=float, default=12, show_default=True, help="SLURM time limit per job")
@click.option("--partition", default=None, help="SLURM partition (e.g. the cluster's CPU partition)")
@click.option("--mem-gb", type=int, default=32, show_default=True, help="SLURM memory per job (F37)")
@cluster.add_cli_options
def main(method, benchmark, budget, n_per_program, sample_seed, evaluation, rerun_killed, pre_f59_sample,
         timeout_hours, partition, mem_gb, dry_run, local, no_container, limit, pack):
    if pack is not None:
        raise click.UsageError("--pack is for GPU jobs; symbolic baselines run on CPUs")
    bench = BENCHMARKS[benchmark]
    out = run_dir(method, budget, benchmark=benchmark)
    python = sys.executable if no_container else "python"
    if evaluation and n_per_program is not None:
        raise click.UsageError("--evaluation and --n-per-program are exclusive")
    from rasping.config import EVALUATION, GP_TUNING

    if evaluation and (method != "bfs" or budget != EVALUATION.bfs_budget):
        raise click.UsageError(f"--evaluation runs --method bfs at --budget {EVALUATION.bfs_budget} "
                               "(the tuned GP has experiments/gp_evaluation/)")
    if rerun_killed and not (evaluation and mem_gb >= GP_TUNING.kill_limit_gb):
        raise click.UsageError(f"--rerun-killed needs --evaluation and --mem-gb >= {GP_TUNING.kill_limit_gb}")
    if evaluation:
        from rasping import tuning

        mutants = tuning.evaluation_mutants(benchmark)
    elif n_per_program is None:
        mutants = bench.mutants()
    else:
        mutants = [bench.get(j) for p in bench.programs()
                   for j in bench.stratified_sample(p, n_per_program, sample_seed, history=pre_f59_sample)]
    if rerun_killed:
        moved = move_killed(out, {m.job_id for m in mutants}, GP_TUNING.kill_limit_gb, dry_run)
        print(f"{'would move' if dry_run else 'moved'} {len(moved)} killed records to {out / 'killed'}: {moved}")
    todo = [m for m in mutants if not (out / f"{m.job_id}.json").exists()]
    if rerun_killed:  # only those: other missing records may be queued runs of an earlier launch
        todo = [m for m in mutants if m.job_id in set(moved)]
    print(f"{benchmark} {method} budget {budget}: {len(mutants) - len(todo)}/{len(mutants)} done, "
          f"{len(todo)} to run")
    commands = [[python, RUN_SCRIPT, "--method", method, "--job-id", m.job_id,
                 "--budget", str(budget)] for m in todo]
    cluster.submit_from_cli(
        commands, f"{experiment(benchmark)}_{method}_budget{budget}", dry_run, local, no_container, limit,
        gpu=False, timeout_min=int(timeout_hours * 60), mem_gb=mem_gb,
        **({"slurm_partition": partition} if partition else {}),
        slurm_additional_parameters={},  # CPU-only: drop the default GPU (MIG) reservation
    )


if __name__ == "__main__":
    main()
