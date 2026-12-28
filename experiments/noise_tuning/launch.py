"""Launch the learning-rate tuning of the noisy starts (`config.NOISE_TUNING`, F64): the
references' tuning protocol (`TuningDesign`) for each `mixed:<a>`.

One run per (tuning mutant, start, learning rate) at the design's seed, writing
`runs/noise_tuning/<program>/<job_id>/<start with ':' as '_'>_<settings>_seed_<s>/`. Finished
runs are skipped (relaunch only once `squeue --me` shows no job of it left).

    python experiments/noise_tuning/launch.py --pack 8 --dry-run
    python -m rasping.results collect noise_tuning --version v2
    python experiments/noise_tuning/analyze.py --version v2
"""

import importlib.util

import click

from rasping import cluster, tuning
from rasping.config import NOISE_EVALUATION, NOISE_TUNING, REPO_ROOT, RUNS_DIR

_spec = importlib.util.spec_from_file_location("evaluation_launch", REPO_ROOT / "experiments/evaluation/launch.py")
evaluation_launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation_launch)


def run_dir(program: str, job_id: str, start: str, config: tuning.Config, seed: int,
            experiment: str = NOISE_EVALUATION.tuning_experiment):
    return RUNS_DIR / experiment / program / job_id / f"{start.replace(':', '_')}_{config.settings}_seed_{seed}"


def commands(design=NOISE_TUNING) -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the design's run count and its mutant count."""
    configs = tuning.tuning_configs(design)
    mutants = evaluation_launch.interleaved(tuning.all_tuning_mutants(design))
    out = []
    # Configs and starts outer, mutants inner and interleaved across programs (as the tuned
    # evaluation), so the heavy programs do not share a packed job (F54). Packing does not
    # change what a run computes.
    for c in configs:
        for start in design.starts:
            for m in mutants:
                d = run_dir(m.program, m.job_id, start, c, design.seed)
                if not (d / "run.json").exists():
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(d),
                                "--init", start, "--seed", str(design.seed), "--selection", design.selection,
                                *c.args()])
    return out, len(configs) * len(design.starts) * len(mutants), len(mutants)


@click.command()
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(timeout_hours, **cli):
    cmds, n, n_mutants = commands()
    print(f"noise tuning: {n_mutants} mutants x {len(NOISE_TUNING.starts)} starts x "
          f"{len(NOISE_TUNING.learning_rates)} rates = {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, NOISE_EVALUATION.tuning_experiment, timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
