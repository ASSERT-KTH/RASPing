"""Launch the tuned evaluation (`config.EvaluationDesign`, F61): every evaluation mutant of a
benchmark x start (at its tuned learning rate) x seed.

Writes `runs/evaluation_<benchmark>/<program>/<job_id>/<start>_<settings>_seed_<s>/`; runs with a
run.json are skipped. Queued and running runs have none, so relaunch (e.g. at `--pack 4` after
OOMs, F54) only once `squeue --me` shows no job of the experiment left.

    python experiments/evaluation/launch.py --benchmark tracrbench --pack 8 --dry-run
    python -m rasping.results collect evaluation_tracrbench --version v2
"""

import click

from rasping import cluster, tuning
from rasping.config import EVALUATION, RUNS_DIR


def run_dir(benchmark: str, program: str, job_id: str, start: str, config: tuning.Config, seed: int):
    return RUNS_DIR / EVALUATION.experiment(benchmark) / program / job_id / f"{start}_{config.settings}_seed_{seed}"


def start_configs(design=EVALUATION) -> list[tuple[str, tuning.Config]]:
    out = []
    for start, lr in design.learning_rates:
        c = tuning.Config("", lr, design.logit_scale, design.adam_eps)
        out.append((start, tuning.Config(c.settings, lr, design.logit_scale, design.adam_eps)))
    return out


def interleaved(mutants: list) -> list:
    """Programs spread in proportion to their size: a program's i-th of n mutants sits at
    (i + 0.5) / n, so every stretch of the list holds every program in its share."""
    from collections import Counter

    n = Counter(m.program for m in mutants)
    seen = Counter()
    keyed = []
    for m in mutants:  # benchmark order: by program, then job id
        keyed.append(((seen[m.program] + 0.5) / n[m.program], m.program, m.job_id, m))
        seen[m.program] += 1
    return [k[-1] for k in sorted(keyed, key=lambda k: k[:3])]


def commands(benchmark: str, design=EVALUATION) -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the run count and the mutant count."""
    mutants = interleaved(tuning.evaluation_mutants(benchmark))
    out = []
    # Seeds and starts outer, mutants inner and interleaved across programs, so each packed
    # job's 16-command queue holds up to 16 programs and heavy ones do not share a GPU (F54).
    for seed in design.seeds:
        for start, c in start_configs(design):
            for m in mutants:
                d = run_dir(benchmark, m.program, m.job_id, start, c, seed)
                if not (d / "run.json").exists():
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(d),
                                "--init", start, "--seed", str(seed), "--selection", design.selection,
                                *c.args()])
    return out, len(mutants) * len(design.learning_rates) * len(design.seeds), len(mutants)


@click.command()
@click.option("--benchmark", type=click.Choice(EVALUATION.benchmarks), required=True)
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(benchmark, timeout_hours, **cli):
    cmds, n, n_mutants = commands(benchmark)
    print(f"evaluation {benchmark}: {n_mutants} mutants x {len(EVALUATION.learning_rates)} starts x "
          f"{len(EVALUATION.seeds)} seeds = {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, EVALUATION.experiment(benchmark), timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
