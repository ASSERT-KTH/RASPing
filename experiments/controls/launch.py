"""Launch the M3/M4 controls on the correct reference programs (`config.ControlsDesign`, F51).

One SLURM job (a MIG slice) per run, each `python -m rasping.repair --job-id reference:<program>`
writing `runs/controls/<arm>/<program>/<run>/`. Finished runs are skipped.

    python experiments/controls/launch.py --dry-run
    python experiments/controls/launch.py [--arm calibration --arm reference_xavier]
    python -m rasping.results collect controls --version v2
"""

import click

from rasping import cluster
from rasping.benchmarks import BENCHMARKS, REFERENCE
from rasping.config import CONTROLS, RUNS_DIR, V2_SEEDS

ARMS = ("calibration", "reference_xavier")


def programs_with_mutants() -> list[str]:
    """Every program that has benchmark mutants (RaspBugs, TracrBench, InterpBench)."""
    return sorted({p for b in BENCHMARKS.values() for p in b.programs()})


def runs(arm: str) -> list[tuple[str, list[str]]]:
    """(run directory name, extra repair arguments) of every run of `arm`, per program."""
    if arm == "calibration":  # --patience 0: no early stopping, every run trains all its epochs
        return [(f"compiled_T{t:g}_eps{e:g}_seed_{s}",
                 ["--init", "compiled", "--seed", str(s), "--logit-scale", f"{t:g}", "--adam-eps", f"{e:g}",
                  "--n-epochs", str(CONTROLS.calibration_epochs), "--patience", "0"])
                for t in CONTROLS.logit_scales for e in CONTROLS.adam_eps for s in CONTROLS.calibration_seeds]
    if arm == "reference_xavier":
        return [(f"xavier_seed_{s}", ["--init", "xavier", "--seed", str(s)]) for s in V2_SEEDS]
    raise ValueError(arm)


@click.command()
@click.option("--arm", "arms", multiple=True, type=click.Choice(ARMS), default=ARMS, show_default=True)
@click.option("--program", "only", multiple=True, help="Only these programs")
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(arms, only, timeout_hours, **cli):
    names = list(only) or programs_with_mutants()
    commands = []
    for arm in arms:
        n = 0
        # Settings outer, programs inner: a packed job's queue mixes programs (memory, run length).
        for name, args in runs(arm):
            for program in names:
                out = RUNS_DIR / "controls" / arm / program / name
                n += 1
                if not (out / "run.json").exists():
                    commands.append(["python", "-m", "rasping.repair", "--job-id", f"{REFERENCE}{program}",
                                     "--out", str(out), *args])
        print(f"{arm}: {len(names)} programs, {n} runs")
    print(f"{len(commands)} runs to submit")
    cluster.submit_from_cli(commands, "controls", timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
