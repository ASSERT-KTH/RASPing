"""Launch the tuning pilot (`config.TuningPilot`): pilot tuning mutants x starts x configs.

One run per (mutant, start, config) at seed 0, writing
`runs/tuning/<stage>/<program>/<job_id>/<start>_<settings>_seed_<s>/` (settings: lr, logit scale,
Adam eps; `tuning.Config.settings`). Finished runs are skipped.
The calibration of the same programs' references runs through the controls launcher:

    python experiments/tuning/launch.py --dry-run [--pack 7]
    python experiments/controls/launch.py --arm calibration $(python experiments/tuning/launch.py --calibration-programs) --pack 7
    python -m rasping.results collect tuning --version v2
"""

import click

from rasping import cluster, tuning
from rasping.config import RUNS_DIR, TUNING_PILOT


def run_dir(program: str, job_id: str, start: str, config: tuning.Config, seed: int,
            stage: str = TUNING_PILOT.stage):
    return RUNS_DIR / "tuning" / stage / program / job_id / f"{start}_{config.settings}_seed_{seed}"


def commands() -> list[list[str]]:
    d = TUNING_PILOT
    out = []
    # Configs and starts outer, mutants inner: a packed job's queue mixes programs, so neither
    # its memory nor its run lengths pile up on one program.
    for c in tuning.configs(d):
        for start in d.starts:
            for m in tuning.pilot_mutants(d):
                out_dir = run_dir(m.program, m.job_id, start, c, d.seed)
                if not (out_dir / "run.json").exists():
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(out_dir),
                                "--init", start, "--seed", str(d.seed), "--selection", d.selection,
                                *c.args()])
    return out


@click.command()
@click.option("--calibration-programs", is_flag=True,
              help="Print `--program <name>` for the calibration arm of the controls launcher, and exit")
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(calibration_programs, timeout_hours, **cli):
    if calibration_programs:
        names = tuning.pilot_programs() + list(TUNING_PILOT.calibration_extra)
        print(" ".join(f"--program {p}" for p in names))
        return
    cmds = commands()
    n = len(tuning.pilot_mutants()) * len(TUNING_PILOT.starts) * len(tuning.configs())
    print(f"pilot: {len(tuning.pilot_mutants())} mutants x {len(TUNING_PILOT.starts)} starts x "
          f"{len(tuning.configs())} configs = {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, "tuning", timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
