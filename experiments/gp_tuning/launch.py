"""Launch the pre-registered GP tuning (`config.GPTuningDesign`): the 116 tuning mutants x
(population size, tournament size), one CPU job per run.

Each run writes `runs/gp_tuning/<stage>/gp_pop<P>_k<K>_budget<B>_seed<S>/<job_id>.json`
(`experiments/symbolic_baselines/run.py --out`, which adds `val_acc`). Finished runs are skipped.

    python experiments/gp_tuning/launch.py --dry-run
    python experiments/gp_tuning/launch.py            # CPU partition config.CPU_PARTITION
    python experiments/gp_tuning/analyze.py --version v2
"""

import click

from rasping import cluster, tuning
from rasping.config import CPU_PARTITION, GP_TUNING, RUNS_DIR

RUN_SCRIPT = "experiments/symbolic_baselines/run.py"


def record_path(job_id: str, population_size: int, tournament_k: int, design=GP_TUNING):
    return RUNS_DIR / "gp_tuning" / design.stage / tuning.gp_run_name(population_size, tournament_k, design) / f"{job_id}.json"


def commands(design=GP_TUNING, python: str = "python") -> tuple[list[list[str]], int]:
    """Commands of unfinished runs and the design's run count."""
    mutants = tuning.all_tuning_mutants()
    out = []
    # Mutants outer: a mutant's long runs are spread over the array rather than bunched.
    for m in mutants:
        for p, k in tuning.gp_configs(design):
            path = record_path(m.job_id, p, k, design)
            if not path.exists():
                out.append([python, RUN_SCRIPT, "--method", "gp", "--job-id", m.job_id,
                            "--budget", str(design.budget), "--population-size", str(p),
                            "--tournament-k", str(k), "--seed", str(design.seed),
                            "--eval-timeout", str(design.eval_timeout), "--out", str(path)])
    return out, len(mutants) * len(tuning.gp_configs(design))


@click.command()
@click.option("--timeout-hours", type=float, default=24, show_default=True, help="SLURM time limit per job")
@click.option("--partition", default=CPU_PARTITION, show_default=True,
              help="SLURM partition: a CPU one (CPU-only jobs on GPU nodes are cancelled)")
@click.option("--mem-gb", type=int, default=32, show_default=True, help="SLURM memory per job (F37)")
@cluster.add_cli_options
def main(timeout_hours, partition, mem_gb, dry_run, local, no_container, limit, pack):
    if pack is not None:
        raise click.UsageError("--pack is for GPU jobs; GP runs on CPUs")
    import sys
    cmds, n = commands(python=sys.executable if no_container else "python")
    print(f"GP tuning ({GP_TUNING.stage}): {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(
        cmds, "gp_tuning", dry_run, local, no_container, limit,
        gpu=False, timeout_min=int(timeout_hours * 60), mem_gb=mem_gb,
        **({"slurm_partition": partition} if partition else {}),
        slurm_additional_parameters={},  # CPU-only: drop the default GPU (MIG) reservation
    )


if __name__ == "__main__":
    main()
