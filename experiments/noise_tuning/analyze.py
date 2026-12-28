"""The learning-rate choice of the noisy starts (`config.NOISE_TUNING`, F64), by the references'
pre-registered rule (`tuning.choose_learning_rates`: validation only), and the edge rule (F58).

    python -m rasping.results collect noise_tuning --version v2
    python experiments/noise_tuning/analyze.py --version v2

Prints the choice next to the references' (`results/<version>/tuning`, for context) and writes
`noise_tuning_choice.tex`. Copy the chosen rates into `NoiseEvaluationDesign.learning_rates`
only once the edge rule says the search is done.
"""

import click

from rasping import tables, tuning
from rasping.config import NOISE_EVALUATION, NOISE_TUNING, TUNING
from rasping.results import load_runs, results_dir


def choice(runs, design=NOISE_TUNING):
    """The choice table and the next rate to add (None when the search is done)."""
    c = tuning.choose_learning_rates(runs, design)
    return c, tuning.next_extension(c, design)


@click.command()
@click.option("--version", default="v2", show_default=True)
def main(version):
    runs = load_runs(version, NOISE_EVALUATION.tuning_experiment, with_mutant_info=False)
    c, nxt = choice(runs)
    print(f"Noise tuning: {len(runs)} runs, {runs['job_id'].nunique()} mutants. "
          "The choice uses validation only; test columns are reported, never used.\n")
    print(c.to_markdown(index=False))
    top = max(NOISE_TUNING.learning_rates)
    if nxt is not None:
        print(f"\nEdge rule (F58): a start chose the largest rate {top:g}; add lr {nxt:g} to "
              "NOISE_TUNING.learning_rates and run it before choosing.")
    else:
        chosen = [(r.init, r.learning_rate) for r in c[c["chosen"]].itertuples()]
        edge = [i for i, lr in chosen if lr == top]
        print(f"\nEdge rule (F58): {'at the edge, no extension left: ' + str(edge) if edge else 'search done'}.")
        print(f"NoiseEvaluationDesign.learning_rates = {tuple((i, float(f'{lr:g}')) for i, lr in chosen)}")
    rows = [[r.init, f"{r.learning_rate:g}", r.runs, r.val_100, r.val_99, f"{r.median_epochs:.0f}",
             r.test_100, r.test_99, "yes" if r.chosen else ""] for r in c.itertuples()]
    tables.write_table(version, "noise_tuning_choice.tex", tables.latex_table(
        ["start", "lr", "mutants", r"val 100\%", r"val 99\%", "epochs", r"test 100\%", r"test 99\%", "chosen"],
        rows))

    if (results_dir(version, "tuning") / "runs.csv").exists():  # context only, after the decision
        ref = load_runs(version, "tuning", with_mutant_info=False)
        ref = tuning.choose_learning_rates(ref[ref["run_dir"].str.contains(f"/tuning/{TUNING.stage}/")], TUNING)
        print("\nreferences (TuningDesign), chosen rows:")
        print(ref[ref["chosen"]].to_markdown(index=False))

if __name__ == "__main__":
    main()
