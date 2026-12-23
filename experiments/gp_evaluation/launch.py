"""Launch the tuned GP evaluation (`config.EvaluationDesign`, F60, F61): GP at the tuned
(population, tournament) on every evaluation mutant of a benchmark, at the evaluation seeds,
one CPU job per run.

Writes `runs/gp_evaluation_<benchmark>/gp_pop<P>_k<K>_budget<B>_seed<S>/<job_id>.json`
(`experiments/symbolic_baselines/run.py --out`). Records are skipped once written; queued runs
have none, so relaunch only once `squeue --me` shows none of the experiment's jobs left. Runs
with a worker killed below `GPTuningDesign.kill_limit_gb` (F37): `--rerun-killed --mem-gb 128`
moves their records to `runs/gp_evaluation_<benchmark>/killed/` and resubmits them.

    python experiments/gp_evaluation/launch.py --benchmark tracrbench --dry-run
    python experiments/gp_evaluation/launch.py --benchmark tracrbench
    python experiments/gp_evaluation/collect.py --benchmark tracrbench --version v2
"""

import json
import shutil
import sys

import click

from rasping import cluster, tuning
from rasping.config import CPU_PARTITION, EVALUATION, GP_TUNING, RUNS_DIR

RUN_SCRIPT = "experiments/symbolic_baselines/run.py"


def experiment(benchmark: str) -> str:
    return f"gp_evaluation_{benchmark}"


def record_path(benchmark: str, job_id: str, seed: int, design=EVALUATION, gp=GP_TUNING):
    p, k = design.gp_setting
    return RUNS_DIR / experiment(benchmark) / f"gp_pop{p}_k{k}_budget{gp.budget}_seed{seed}" / f"{job_id}.json"


def commands(benchmark: str, python: str = "python", design=EVALUATION, gp=GP_TUNING):
    """Commands of unfinished runs and the run count."""
    mutants = tuning.evaluation_mutants(benchmark)
    p, k = design.gp_setting
    out = []
    for seed in design.seeds:
        for m in mutants:
            path = record_path(benchmark, m.job_id, seed, design, gp)
            if not path.exists():
                out.append([python, RUN_SCRIPT, "--method", "gp", "--job-id", m.job_id,
                            "--budget", str(gp.budget), "--population-size", str(p), "--tournament-k", str(k),
                            "--seed", str(seed), "--eval-timeout", str(gp.eval_timeout), "--out", str(path)])
    return out, len(mutants) * len(design.seeds)


def move_killed(benchmark: str, gp=GP_TUNING) -> int:
    """Move aside the records with a worker killed below the memory limit; return how many."""
    n = 0
    root = RUNS_DIR / experiment(benchmark)
    for fp in sorted(root.glob("gp_*/*.json")):
        rec = json.loads(fp.read_text())
        if rec.get("num_killed", 0) > 0 and not (rec.get("mem_limit_gb") or 0) >= gp.kill_limit_gb:
            dest = root / "killed" / fp.parent.name / fp.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(fp, dest)
            n += 1
    return n


@click.command()
@click.option("--benchmark", type=click.Choice(EVALUATION.benchmarks), required=True)
@click.option("--timeout-hours", type=float, default=24, show_default=True, help="SLURM time limit per job")
@click.option("--partition", default=CPU_PARTITION, show_default=True,
              help="SLURM partition: a CPU one (CPU-only jobs on GPU nodes are cancelled)")
@click.option("--mem-gb", type=int, default=32, show_default=True, help="SLURM memory per job (F37)")
@click.option("--rerun-killed", is_flag=True,
              help="Move aside records with a worker killed below the memory limit, and resubmit them")
@cluster.add_cli_options
def main(benchmark, timeout_hours, partition, mem_gb, rerun_killed, dry_run, local, no_container, limit, pack):
    if pack is not None:
        raise click.UsageError("--pack is for GPU jobs; GP runs on CPUs")
    if rerun_killed:
        if mem_gb < GP_TUNING.kill_limit_gb:
            raise click.UsageError(f"--rerun-killed needs --mem-gb {GP_TUNING.kill_limit_gb}")
        if dry_run:
            raise click.UsageError("--rerun-killed moves records; run it without --dry-run")
        print(f"moved {move_killed(benchmark)} killed records aside")
    cmds, n = commands(benchmark, python=sys.executable if no_container else "python")
    print(f"GP evaluation {benchmark} (pop, k = {EVALUATION.gp_setting}, seeds {list(EVALUATION.seeds)}): "
          f"{n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(
        cmds, experiment(benchmark), dry_run, local, no_container, limit,
        gpu=False, timeout_min=int(timeout_hours * 60), mem_gb=mem_gb, slurm_partition=partition,
        slurm_additional_parameters={},  # CPU-only: drop the default GPU (MIG) reservation
    )


if __name__ == "__main__":
    main()
