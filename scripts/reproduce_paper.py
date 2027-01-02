"""Regenerate every paper table and figure from the tidy result tables.

    python scripts/reproduce_paper.py                   # v1_tmlr (the TMLR submission)
    python scripts/reproduce_paper.py --version v2      # the resubmission (F61-F65)

Runs each experiment's analysis; outputs go to paper_artifacts/<version>/. No GPU and no
raw runs needed. v1_tmlr: every table and figure of the submission except Figures 1 and 6
(trajectories), which need raw trajectory.pkl files (experiments/trajectories/plot.py).
v2: the tuned evaluation and the initialization sweep on every benchmark
(experiments/{evaluation,noise_evaluation}/analyze.py per benchmark, then their plot.py).
The pre-tuning v2 analyses (main_repair etc.) are not run: their v2_* artifacts are stale
(F65). All figures use the shared style in rasping/style.py.
"""

import subprocess
import sys

import click

from rasping.config import ARTIFACTS_DIR, REPO_ROOT, RESULTS_DIR

#: (script, extra arguments, paper artifacts it produces), per version
ANALYSES = [
    ("experiments/main_repair/analyze.py", [], "Table 1, Table 5, Fig 3, Fig 7"),
    ("experiments/symbolic_baselines/analyze.py", [], "Fig 4, Fig 5"),
    ("experiments/spec_size/analyze.py", [], "Table 8, Fig 8"),
    ("experiments/init_control/analyze.py", [], "Table 2, Table 9, Fig 9, Fig 10"),
]
_V2_BENCHMARKS = ("raspbugs", "interpbench", "tracrbench")
ANALYSES_V2 = [
    *[("experiments/evaluation/analyze.py", ["--benchmark", b], f"eval_{b}_*") for b in _V2_BENCHMARKS],
    *[("experiments/noise_evaluation/analyze.py", ["--benchmark", b], f"noise_eval_{b}_*") for b in _V2_BENCHMARKS],
    ("experiments/noise_evaluation/plot.py", [], "noise_sweep_*"),
    ("experiments/evaluation/plot.py", [], "eval_* figures, eval_main_*, eval_cost, eval_per_program_*, "
                                          "tuning_sensitivity"),
]


@click.command()
@click.option("--version", default="v1_tmlr", show_default=True)
def main(version):
    if not (RESULTS_DIR / version).exists():
        sys.exit(f"No results for version {version!r} in {RESULTS_DIR}")
    failed = []
    for script, extra, what in (ANALYSES_V2 if version == "v2" else ANALYSES):
        print(f"\n=== {script} {' '.join(extra)}  ({what})", flush=True)
        r = subprocess.run([sys.executable, str(REPO_ROOT / script), "--version", version, *extra])
        if r.returncode:
            failed.append(script)
    print(f"\nArtifacts in {ARTIFACTS_DIR / version}")
    if failed:
        sys.exit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
