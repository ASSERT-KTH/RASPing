"""Launch the evaluation of the noisy starts (`config.NoiseEvaluationDesign`, F64): every
evaluation mutant of a benchmark x `mixed:<a>` (at its tuned learning rate) x seed.

Refuses to run until `NoiseEvaluationDesign.learning_rates` holds the tuning's choice
(`experiments/noise_tuning/analyze.py`). Writes
`runs/noise_evaluation_<benchmark>/<program>/<job_id>/<start with ':' as '_'>_<settings>_seed_<s>/`;
runs with a run.json are skipped (relaunch, e.g. at `--pack 4` after OOMs, F54, only once
`squeue --me` shows no job of it left).

    python experiments/noise_evaluation/launch.py --benchmark interpbench --pack 8 --dry-run
    python experiments/noise_evaluation/launch.py --benchmark tracrbench --pack 8 --dry-run
    python -m rasping.results collect noise_evaluation_interpbench --version v2
"""

import importlib.util

import click

from rasping import cluster, tuning
from rasping.config import NOISE_EVALUATION, REPO_ROOT, RUNS_DIR

_spec = importlib.util.spec_from_file_location("evaluation_launch", REPO_ROOT / "experiments/evaluation/launch.py")
evaluation_launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation_launch)


def start_configs(design=NOISE_EVALUATION) -> list[tuple[str, tuning.Config]]:
    """(start, config) per alpha, in `alphas` order; raises until the rates are set."""
    if design.learning_rates is None:
        raise ValueError("NoiseEvaluationDesign.learning_rates is not set: run the noise tuning "
                         "(experiments/noise_tuning/) and copy its choice first")
    lrs = dict(design.learning_rates)
    if sorted(lrs) != sorted(design.starts()) or len(lrs) != len(design.learning_rates):
        raise ValueError(f"learning_rates {design.learning_rates} must give one rate to each of {design.starts()}")
    out = []
    for start in design.starts():
        c = tuning.Config("", lrs[start], design.logit_scale, design.adam_eps)
        out.append((start, tuning.Config(c.settings, lrs[start], design.logit_scale, design.adam_eps)))
    return out


def run_dir(benchmark: str, program: str, job_id: str, start: str, config: tuning.Config, seed: int,
            design=NOISE_EVALUATION):
    return (RUNS_DIR / design.experiment(benchmark) / program / job_id
            / f"{start.replace(':', '_')}_{config.settings}_seed_{seed}")


def commands(benchmark: str, design=NOISE_EVALUATION) -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the run count and the mutant count."""
    starts = start_configs(design)
    mutants = evaluation_launch.interleaved(tuning.evaluation_mutants(benchmark))
    out = []
    # As the tuned evaluation: seeds and starts outer, mutants inner and interleaved (F54).
    for seed in design.seeds:
        for start, c in starts:
            for m in mutants:
                d = run_dir(benchmark, m.program, m.job_id, start, c, seed, design)
                if not (d / "run.json").exists():
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(d),
                                "--init", start, "--seed", str(seed), "--selection", design.selection,
                                *c.args()])
    return out, len(mutants) * len(starts) * len(design.seeds), len(mutants)


@click.command()
@click.option("--benchmark", type=click.Choice(NOISE_EVALUATION.benchmarks), required=True)
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(benchmark, timeout_hours, **cli):
    cmds, n, n_mutants = commands(benchmark)
    print(f"noise evaluation {benchmark}: {n_mutants} mutants x {len(NOISE_EVALUATION.alphas)} starts x "
          f"{len(NOISE_EVALUATION.seeds)} seeds = {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, NOISE_EVALUATION.experiment(benchmark), timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
