"""Launch the pre-registered tuning (`config.TuningDesign`, default) or its pilot
(`config.TuningPilot`, `--design pilot`): tuning mutants x starts x configs.

One run per (mutant, start, config) at the design's seed, writing
`runs/tuning/<stage>/<program>/<job_id>/<start>_<settings>_seed_<s>/` (settings: lr, logit scale,
Adam eps; `tuning.Config.settings`). Finished runs are skipped.
The calibration of the same programs' references runs through the controls launcher:

    python experiments/tuning/launch.py --dry-run --pack 8               # tuning (116 mutants x 3 starts x grid)
    python experiments/tuning/launch.py --design pilot --dry-run [--pack 7]
    python experiments/controls/launch.py --arm calibration $(python experiments/tuning/launch.py --calibration-programs) --pack 7
    python -m rasping.results collect tuning --version v2
"""

import click

from rasping import cluster, tuning
from rasping.benchmarks import TRACRBENCH
from rasping.config import RUNS_DIR, TUNING, TUNING_PILOT


def run_dir(program: str, job_id: str, start: str, config: tuning.Config, seed: int,
            stage: str = TUNING_PILOT.stage):
    return RUNS_DIR / "tuning" / stage / program / job_id / f"{start}_{config.settings}_seed_{seed}"


def commands(design: str = "tuning") -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the design's run count and its mutant count."""
    d = TUNING if design == "tuning" else TUNING_PILOT
    configs = tuning.tuning_configs(d) if design == "tuning" else tuning.configs(d)
    mutants = tuning.all_tuning_mutants(d) if design == "tuning" else tuning.pilot_mutants(d)
    # A run under the id of a dropped duplicate (same program and source, F59) is this run.
    copies = {}
    for m in TRACRBENCH.mutants(history=True):
        if TRACRBENCH.duplicate_of(m.job_id):
            copies.setdefault(TRACRBENCH.duplicate_of(m.job_id), []).append(m.job_id)
    out = []
    # Configs and starts outer, mutants inner: a packed job's queue mixes programs (8 per
    # 16-command queue in the tuning), so neither its memory nor its run lengths pile up on one.
    for c in configs:
        for start in d.starts:
            for m in mutants:
                out_dir = run_dir(m.program, m.job_id, start, c, d.seed, d.stage)
                done = [run_dir(m.program, j, start, c, d.seed, d.stage) for j in [m.job_id, *copies.get(m.job_id, [])]]
                if not any((x / "run.json").exists() for x in done):
                    out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(out_dir),
                                "--init", start, "--seed", str(d.seed), "--selection", d.selection,
                                *c.args()])
    return out, len(configs) * len(d.starts) * len(mutants), len(mutants)


@click.command()
@click.option("--calibration-programs", is_flag=True,
              help="Print `--program <name>` for the calibration arm of the controls launcher, and exit")
@click.option("--design", type=click.Choice(["tuning", "pilot"]), default="tuning", show_default=True,
              help="tuning: config.TuningDesign (pre-registered); pilot: config.TuningPilot")
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(calibration_programs, design, timeout_hours, **cli):
    if calibration_programs:
        names = tuning.pilot_programs() + list(TUNING_PILOT.calibration_extra)
        print(" ".join(f"--program {p}" for p in names))
        return
    cmds, n, n_mutants = commands(design)
    stage = (TUNING if design == "tuning" else TUNING_PILOT).stage
    print(f"{design} ({stage}): {n_mutants} mutants, {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, "tuning", timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
