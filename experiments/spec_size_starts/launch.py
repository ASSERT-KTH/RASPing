"""Launch the specification-size study of the starts (`config.SpecSizeDesign`): every RaspBugs
evaluation mutant x start (rescaled, mixed:0.25, xavier; each at its tuned rate) x training size
N (validation N // 8), at one seed, with the evaluation's budget and patience in gradient steps
(`SpecSizeDesign.epochs_and_patience`). N = 40,000 reuses the tuned evaluation's runs.

Writes `runs/spec_size_starts/<program>/<job_id>/<start>_<settings>_n<N>_seed_<s>/`; runs with a
run.json are skipped (relaunch only once `squeue --me` shows no job of it left).

Commands are interleaved so that every stretch of the list mixes the (start, N) combinations and
programs: each packed job then holds large-N runs that keep its GPU busy next to the quick
small-N ones (Berzelius cancels GPU jobs that draw too little power), and heavy programs do not
share a GPU (F54).

    python experiments/spec_size_starts/launch.py --pack 8 --dry-run
    python -m rasping.results collect spec_size_starts --version v2
"""

import importlib.util

import click

from rasping import cluster, tuning
from rasping.config import EVALUATION, REPO_ROOT, RUNS_DIR, SPEC_SIZE

_spec = importlib.util.spec_from_file_location("evaluation_launch", REPO_ROOT / "experiments/evaluation/launch.py")
evaluation_launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation_launch)


def config(start: str, design=SPEC_SIZE) -> tuning.Config:
    lr = design.learning_rate(start)
    c = tuning.Config("", lr, EVALUATION.logit_scale, EVALUATION.adam_eps)
    return tuning.Config(c.settings, lr, EVALUATION.logit_scale, EVALUATION.adam_eps)


def run_dir(program: str, job_id: str, start: str, n: int, design=SPEC_SIZE):
    return (RUNS_DIR / design.experiment / program / job_id
            / f"{start.replace(':', '_')}_{config(start, design).settings}_n{n}_seed_{design.seed}")


def commands(design=SPEC_SIZE) -> tuple[list[list[str]], int, int]:
    """Commands of unfinished runs, the run count and the mutant count."""
    mutants = evaluation_launch.interleaved(tuning.evaluation_mutants(design.benchmark))
    combos = [(s, n) for n in design.sizes for s in design.starts]
    n_m, n_c = len(mutants), len(combos)
    step = max(1, n_m // n_c)  # consecutive commands: different combinations and different mutants
    out = []
    for i in range(n_m):
        for k, (start, n) in enumerate(combos):
            m = mutants[(i + k * step) % n_m]
            epochs, patience = design.epochs_and_patience(n)
            d = run_dir(m.program, m.job_id, start, n, design)
            if not (d / "run.json").exists():
                out.append(["python", "-m", "rasping.repair", "--job-id", m.job_id, "--out", str(d),
                            "--init", start, "--seed", str(design.seed), "--selection", EVALUATION.selection,
                            "--n-train", str(n), "--n-val", str(n // 8), "--n-epochs", str(epochs),
                            "--patience", str(patience), *config(start, design).args()])
    return out, n_m * n_c, n_m


@click.command()
@click.option("--timeout-hours", type=float, default=24, show_default=True)
@cluster.add_cli_options
def main(timeout_hours, **cli):
    cmds, n, n_mutants = commands()
    print(f"spec size (starts): {n_mutants} mutants x {len(SPEC_SIZE.starts)} starts x {len(SPEC_SIZE.sizes)} sizes "
          f"= {n} runs; {n - len(cmds)} done, {len(cmds)} to submit")
    cluster.submit_from_cli(cmds, SPEC_SIZE.experiment, timeout_min=int(timeout_hours * 60), **cli)


if __name__ == "__main__":
    main()
