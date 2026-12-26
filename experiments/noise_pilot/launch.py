"""Launch the noise pilot (`config.NoisePilot`, F63): every development mutant x arm x seed.

Arms: the tuned rescaled and xavier (references) and `mixed:<a>` at each alpha and tuned
learning rate. Writes `runs/noise_pilot/<program>/<job_id>/<init>_<settings>_seed_<s>/`; runs
with a run.json are skipped (relaunch only once `squeue --me` shows no job of it left).

    python experiments/noise_pilot/build_devset.py --results-dir ...   # once, first
    python experiments/noise_pilot/launch.py --pack 8 --dry-run
    python -m rasping.results collect noise_pilot --version v2
"""

import importlib.util

import click

from rasping import cluster, tuning
from rasping.benchmarks import BENCHMARKS
from rasping.config import NOISE_PILOT, REPO_ROOT, RUNS_DIR

_spec = importlib.util.spec_from_file_location("evaluation_launch", REPO_ROOT / "experiments/evaluation/launch.py")
evaluation_launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation_launch)


def dev_mutants(design=NOISE_PILOT) -> list:
    """The development mutants of the design's programs; raises if any program has none."""
    out = []
    for b, p in design.programs:
        ms = BENCHMARKS[b].dev_mutants(p)
        if len(ms) != design.n_per_program:
            raise ValueError(f"{b}/{p}: {len(ms)} dev mutants, expected {design.n_per_program} "
                             f"(run experiments/noise_pilot/build_devset.py)")
        out.extend(ms)
    return out


def config(lr: float, design=NOISE_PILOT) -> tuning.Config:
    c = tuning.Config("", lr, design.logit_scale, design.adam_eps)
    return tuning.Config(c.settings, lr, design.logit_scale, design.adam_eps)


def run_dir(program: str, job_id: str, init: str, lr: float, seed: int, design=NOISE_PILOT):
    return (RUNS_DIR / design.experiment / program / job_id
            / f"{init.replace(':', '_')}_{config(lr, design).settings}_seed_{seed}")


def commands(design=NOISE_PILOT) -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the run count and the mutant count."""
    mutants = evaluation_launch.interleaved(sorted(dev_mutants(design), key=lambda m: (m.program, m.job_id)))
    arms = design.arms()
    out = []
    for seed in design.seeds:
        for init, lr in arms:
            for m in mutants:
                d = run_dir(m.program, m.job_id, init, lr, seed, design)
                if not (d / "run.json").exists():
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(d),
                                "--init", init, "--seed", str(seed), "--selection", design.selection,
                                *config(lr, design).args()])
    return out, len(mutants) * len(arms) * len(design.seeds), len(mutants)


@click.command()
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(timeout_hours, **cli):
    cmds, n, n_mutants = commands()
    print(f"noise pilot: {n_mutants} dev mutants x {len(NOISE_PILOT.arms())} arms x {len(NOISE_PILOT.seeds)} seeds "
          f"= {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, NOISE_PILOT.experiment, timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
