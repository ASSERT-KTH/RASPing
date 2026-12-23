"""The tuned evaluation (`config.EvaluationDesign`, F61): its learning rates are the tuning's
choice, its seeds differ from the tuning's, and it repairs only evaluation mutants."""

import importlib.util

import pandas as pd
import pytest

from rasping import tuning
from rasping.config import EVALUATION, GP_TUNING, REPO_ROOT, TUNING


def _launcher():
    spec = importlib.util.spec_from_file_location("evaluation_launch", REPO_ROOT / "experiments/evaluation/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_learning_rates_are_the_tuning_choice():
    path = REPO_ROOT / "results/v2/tuning/runs.csv"
    assert path.exists(), "results/v2/tuning/runs.csv pins the evaluation's learning rates"
    runs = pd.read_csv(path)
    c = tuning.choose_learning_rates(runs[runs["run_dir"].str.contains(f"/tuning/{TUNING.stage}/")])
    chosen = {r.init: r.learning_rate for r in c[c["chosen"]].itertuples()}
    assert chosen == dict(EVALUATION.learning_rates)
    assert tuning.next_extension(c) is None  # the edge rule ended the search
    assert {s for s, _ in EVALUATION.learning_rates} == set(TUNING.starts)


def test_seeds_and_settings():
    assert set(EVALUATION.seeds).isdisjoint({TUNING.seed, GP_TUNING.seed}) and len(EVALUATION.seeds) == 3
    assert (EVALUATION.logit_scale, EVALUATION.adam_eps, EVALUATION.selection) == \
        (TUNING.logit_scale, TUNING.adam_eps, TUNING.selection)


@pytest.mark.parametrize("benchmark,n", [("tracrbench", 1014), ("raspbugs", 805), ("interpbench", 326)])
def test_commands(benchmark, n):
    mod = _launcher()
    cmds, total, n_mutants = mod.commands(benchmark)
    assert n_mutants == n and total == n * 9
    ev = {m.job_id: m for m in tuning.evaluation_mutants(benchmark)}
    tuned = {m.job_id for m in tuning.all_tuning_mutants()}
    lrs = dict(EVALUATION.learning_rates)
    outs = set()
    for c in cmds:
        a = dict(zip(c[3::2], c[4::2]))
        j = a["--job-id"]
        assert j in ev and j not in tuned
        assert float(a["--learning-rate"]) == lrs[a["--init"]] and int(a["--seed"]) in EVALUATION.seeds
        assert a["--selection"] == EVALUATION.selection and a["--logit-scale"] == "1" and a["--adam-eps"] == "1e-08"
        assert f"/evaluation_{benchmark}/{ev[j].program}/{j}/{a['--init']}_lr{lrs[a['--init']]:g}_" in a["--out"]
        assert a["--out"].endswith(f"_seed_{a['--seed']}")
        outs.add(a["--out"])
    assert len(outs) == len(cmds)
    if len(cmds) == total:  # nothing run yet: every (mutant, start, seed) once
        assert {(c[4], c[8], c[10]) for c in cmds} == {(j, s, str(x)) for j in ev for s in lrs for x in EVALUATION.seeds}
    # packed queues of 16 mix programs (F54): at most 2 runs of a program per queue
    prog = [ev[c[4]].program for c in cmds]
    worst = max(max(pd.Series(prog[i:i + 16]).value_counts()) for i in range(0, len(prog), 16))
    assert worst <= (2 if benchmark != "raspbugs" else 7)  # RaspBugs: most_freq is 273/805


def _analyze():
    spec = importlib.util.spec_from_file_location("evaluation_analyze", REPO_ROOT / "experiments/evaluation/analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_runs(mutants, starts_lrs, seeds, acc=lambda i, s, seed: 1.0):
    rows = []
    for i, m in enumerate(mutants):
        for s, lr in starts_lrs:
            for seed in seeds:
                rows.append({"job_id": m.job_id, "program": m.program, "mutation_order": m.mutation_order,
                             "init": s, "seed": seed, "cfg_learning_rate": lr, "cfg_selection": EVALUATION.selection,
                             "logit_scale": EVALUATION.logit_scale, "adam_eps": EVALUATION.adam_eps,
                             "test_accuracy": acc(i, s, seed)})
    return pd.DataFrame(rows)


def test_analysis_keeps_the_design_and_refuses_incomplete_runs():
    mod = _analyze()
    ev = tuning.evaluation_mutants("interpbench")
    df = _fake_runs(ev, EVALUATION.learning_rates, EVALUATION.seeds)
    other = pd.concat([_fake_runs(ev[:5], [("compiled", 1e-4)], [1]),            # another learning rate
                       _fake_runs(ev[:5], EVALUATION.learning_rates, [0])])      # another seed
    got = mod.evaluation_runs(pd.concat([df, other]), "interpbench")
    assert len(got) == len(df) and set(got["arm"]) == set(mod.STARTS)
    with pytest.raises(ValueError):
        mod.evaluation_runs(df.iloc[1:], "interpbench")


def test_tuned_vs_untuned_pairs_on_shared_mutants():
    mod = _analyze()
    ev = tuning.evaluation_mutants("interpbench")
    tuned = mod.evaluation_runs(_fake_runs(ev, EVALUATION.learning_rates, EVALUATION.seeds), "interpbench")
    # untuned: only the first 100 mutants, all failing; one of them misses a seed (dropped)
    un = _fake_runs(ev[:100], [(s, 1e-4) for s in mod.STARTS], (0, 1, 2), acc=lambda i, s, seed: 0.0)
    un = un.iloc[1:]
    t = mod.tuned_vs_untuned(tuned, un, 1.0)
    assert list(t["start"]) == mod.STARTS and (t["mutants"] == 99).all()
    assert (t["tuned"] == 100).all() and (t["untuned"] == 0).all() and (t["diff"] == 100).all()
