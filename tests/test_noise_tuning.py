"""Tuning and evaluation of the noisy starts (`config.NOISE_TUNING`, `NoiseEvaluationDesign`, F64)."""

import dataclasses
import importlib.util

import numpy as np
import pandas as pd
import pytest

from rasping import tuning
from rasping.benchmarks import get_mutant
from rasping.config import EVALUATION, NOISE_EVALUATION, NOISE_PILOT, NOISE_TUNING, REPO_ROOT, THRESHOLDS, TUNING
from rasping.results import REPAIR_EXPERIMENTS


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), REPO_ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tune_launch = load("experiments/noise_tuning/launch.py")
tune_analyze = load("experiments/noise_tuning/analyze.py")
eval_launch = load("experiments/noise_evaluation/launch.py")
eval_analyze = load("experiments/noise_evaluation/analyze.py")

RATES = (("mixed:0.25", 1e-3), ("mixed:0.5", 1e-3), ("mixed:0.75", 3e-3))
SET = dataclasses.replace(NOISE_EVALUATION, learning_rates=RATES)
arg = lambda c, k: c[c.index(k) + 1]  # noqa: E731


def test_noise_tuning_is_the_references_protocol():
    """Only the starts and the stage differ from `TuningDesign`."""
    assert dataclasses.replace(NOISE_TUNING, starts=TUNING.starts, stage=TUNING.stage,
                               learning_rates=TUNING.learning_rates) == TUNING
    # the grid is the references' grid, extended only by the edge rule (F58)
    n = len(TUNING.learning_rates)
    assert NOISE_TUNING.learning_rates[:n] == TUNING.learning_rates
    assert NOISE_TUNING.learning_rates[n:] == TUNING.extension_rates[:len(NOISE_TUNING.learning_rates) - n]
    assert NOISE_TUNING.starts == ("mixed:0.25", "mixed:0.5", "mixed:0.75") == tuple(NOISE_EVALUATION.starts())
    assert NOISE_EVALUATION.alphas == NOISE_PILOT.alphas
    assert [m.job_id for m in tuning.all_tuning_mutants(NOISE_TUNING)] == [m.job_id for m in tuning.all_tuning_mutants()]
    for e in ("noise_tuning", *(NOISE_EVALUATION.experiment(b) for b in NOISE_EVALUATION.benchmarks)):
        assert e in REPAIR_EXPERIMENTS
    assert (NOISE_EVALUATION.seeds, NOISE_EVALUATION.selection, NOISE_EVALUATION.logit_scale,
            NOISE_EVALUATION.adam_eps) == (EVALUATION.seeds, EVALUATION.selection, EVALUATION.logit_scale,
                                           EVALUATION.adam_eps)


def test_tuning_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(tune_launch, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = tune_launch.commands()
    assert (n, n_mutants, len(cmds)) == (116 * 3 * len(NOISE_TUNING.learning_rates), 116, n)
    assert {arg(c, "--job-id") for c in cmds} == {m.job_id for m in tuning.all_tuning_mutants()}
    assert {arg(c, "--init") for c in cmds} == set(NOISE_TUNING.starts)
    assert {(arg(c, "--learning-rate"), arg(c, "--logit-scale"), arg(c, "--adam-eps")) for c in cmds} == {
        (f"{lr:g}", "1", "1e-08") for lr in NOISE_TUNING.learning_rates}
    assert {arg(c, "--seed") for c in cmds} == {str(TUNING.seed)}
    assert {arg(c, "--selection") for c in cmds} == {TUNING.selection}
    keys = {(arg(c, "--job-id"), arg(c, "--init"), arg(c, "--learning-rate")) for c in cmds}
    outs = {arg(c, "--out") for c in cmds}
    assert len(keys) == len(outs) == n
    assert all(o.startswith(str(tmp_path / "noise_tuning") + "/") and ":" not in o.split("/")[-1] for o in outs)
    # every packed queue (16 commands) mixes programs (F54)
    for i in range(0, len(cmds) - 15, 16):
        assert len({get_mutant(arg(c, "--job-id")).program for c in cmds[i:i + 16]}) >= 14
    c = cmds[0]
    d = tune_launch.run_dir(get_mutant(arg(c, "--job-id")).program, arg(c, "--job-id"), arg(c, "--init"),
                            tuning.tuning_configs(NOISE_TUNING)[0], NOISE_TUNING.seed)
    assert str(d) == arg(c, "--out")
    d.mkdir(parents=True)
    (d / "run.json").write_text("{}")
    assert len(tune_launch.commands()[0]) == n - 1


def _choice_runs(best):
    """Fake noise-tuning runs: every rate gets 100 val-perfect mutants, `best[start]` gets 110."""
    rows = []
    for init in NOISE_TUNING.starts:
        for lr in NOISE_TUNING.learning_rates:
            for i, m in enumerate(tuning.all_tuning_mutants()):
                ok = i < (110 if best[init] == lr else 100)
                rows.append({"job_id": m.job_id, "init": init, "seed": NOISE_TUNING.seed, "cfg_learning_rate": lr,
                             "logit_scale": 1.0, "adam_eps": 1e-8, "cfg_selection": "val_errors",
                             "returned_val_acc": 1.0 if ok else 0.5, "returned_val_errors": 0 if ok else 3,
                             "n_epochs": 500, "test_accuracy": 0.0})
    # a reference run in the same table is ignored
    rows.append({**rows[0], "init": "xavier"})
    return pd.DataFrame(rows)


def test_tuning_choice_and_edge_rule():
    grid = NOISE_TUNING.learning_rates
    c, nxt = tune_analyze.choice(_choice_runs({"mixed:0.25": grid[1], "mixed:0.5": grid[3], "mixed:0.75": grid[2]}))
    assert dict(c[c["chosen"]][["init", "learning_rate"]].itertuples(index=False)) == {
        "mixed:0.25": grid[1], "mixed:0.5": grid[3], "mixed:0.75": grid[2]}
    assert nxt is None and (c["runs"] == 116).all()
    _, nxt = tune_analyze.choice(_choice_runs({"mixed:0.25": grid[1], "mixed:0.5": grid[-1], "mixed:0.75": grid[2]}))
    assert nxt == NOISE_TUNING.extension_rates[0]
    with pytest.raises(ValueError, match="expected one run"):
        tune_analyze.choice(_choice_runs({s: grid[0] for s in NOISE_TUNING.starts}).iloc[1:])


def test_evaluation_launcher_needs_the_tuned_rates(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="not set"):
        eval_launch.commands("interpbench", dataclasses.replace(NOISE_EVALUATION, learning_rates=None))
    with pytest.raises(ValueError, match="one rate"):
        eval_launch.commands("interpbench", dataclasses.replace(NOISE_EVALUATION, learning_rates=RATES[:2]))
    with pytest.raises(ValueError, match="one rate"):
        eval_launch.commands("interpbench", dataclasses.replace(NOISE_EVALUATION, learning_rates=RATES + RATES[:1]))
    monkeypatch.setattr(eval_launch, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = eval_launch.commands("interpbench", SET)
    assert (n_mutants, n, len(cmds)) == (326, 326 * 3 * 3, 326 * 3 * 3)
    assert {(arg(c, "--init"), arg(c, "--learning-rate")) for c in cmds} == {(s, f"{lr:g}") for s, lr in RATES}
    assert {arg(c, "--seed") for c in cmds} == {str(s) for s in EVALUATION.seeds}
    outs = {arg(c, "--out") for c in cmds}
    assert len(outs) == n and all(o.startswith(str(tmp_path / "noise_evaluation_interpbench") + "/")
                                  and ":" not in o.split("/")[-1] for o in outs)
    c = cmds[0]
    cfg = dict(eval_launch.start_configs(SET))[arg(c, "--init")]
    d = eval_launch.run_dir("interpbench", get_mutant(arg(c, "--job-id")).program, arg(c, "--job-id"),
                            arg(c, "--init"), cfg, int(arg(c, "--seed")), SET)
    assert str(d) == arg(c, "--out")
    d.mkdir(parents=True)
    (d / "run.json").write_text("{}")
    assert len(eval_launch.commands("interpbench", SET)[0]) == n - 1


def _eval_runs(mixed_acc, ref_acc, drop=0):
    """Fake collected runs of the InterpBench evaluation mutants: references at their tuned
    rates and the mixed starts at `RATES`; accuracy functions of (start, mutant index, seed)."""
    rows = []
    arms = [*EVALUATION.learning_rates, *RATES]
    for i, m in enumerate(tuning.evaluation_mutants("interpbench")):
        for init, lr in arms:
            for s in EVALUATION.seeds:
                acc = (mixed_acc if init.startswith("mixed") else ref_acc)(init, i, s)
                rows.append({"job_id": m.job_id, "program": m.program, "mutation_order": m.mutation_order,
                             "init": init, "cfg_learning_rate": lr, "seed": s, "cfg_selection": EVALUATION.selection,
                             "logit_scale": EVALUATION.logit_scale, "adam_eps": EVALUATION.adam_eps,
                             "test_accuracy": acc})
    rows.append({**rows[-1], "cfg_learning_rate": 1e-4})  # another rate: ignored
    df = pd.DataFrame(rows)
    return df.iloc[:-1 - drop].copy() if drop else df


def _tables(df):
    noise = eval_analyze.noise_runs(df, "interpbench", SET)
    ref = load("experiments/evaluation/analyze.py").evaluation_runs(df, "interpbench")
    runs = pd.concat([ref[eval_analyze.COLS], noise[eval_analyze.COLS]], ignore_index=True)
    _tables.runs = runs
    out = [eval_analyze.tables(runs, th, SET) for th in THRESHOLDS]
    return noise, [pd.concat(x) for x in zip(*out)]


def test_evaluation_analysis_and_rule():
    rng = np.random.default_rng(0)
    fail = rng.random(10_000) < 0.3
    noise, (summary, paired, per_program, per_order) = _tables(
        _eval_runs(lambda *_: 1.0, lambda init, i, s: 0.5 if fail[i * 3 + s] else 1.0))
    assert len(noise) == 326 * 3 * 3
    s = summary[summary["threshold"] == 1.0].set_index("method")
    assert set(s.index) == {"compiled", "rescaled", "xavier", *NOISE_EVALUATION.starts()}
    assert (s.loc[NOISE_EVALUATION.starts(), "pass1"] == 100).all() and (s.loc["xavier", "pass1"] < 100)
    assert len(paired) == len(THRESHOLDS) * 3 * 3  # each mixed start minus compiled, rescaled, xavier
    assert eval_analyze.rule(paired, "interpbench", SET)
    bp = eval_analyze.by_pilot(_tables.runs, "interpbench", 1.0)
    pilot = {p for b, p in NOISE_PILOT.programs if b == "interpbench"}
    assert set(bp.index) == {"pilot", "other"} and set(bp.columns) >= {"mutants", "compiled", *NOISE_EVALUATION.starts()}
    n_pilot = sum(m.program in pilot for m in tuning.evaluation_mutants("interpbench"))
    assert (bp.loc["pilot", "mutants"], bp.loc["other", "mutants"]) == (n_pilot, 326 - n_pilot)
    assert (bp[NOISE_EVALUATION.starts()] == 100).all().all()
    assert per_program.index.nunique() == len({m.program for m in tuning.evaluation_mutants("interpbench")}) and set(per_order.index) == {1, 2, 3, 4, 5}
    # one alpha that is no better than xavier fails the rule
    _, (_, paired, _, _) = _tables(_eval_runs(
        lambda init, i, s: (0.5 if fail[i * 3 + s] else 1.0) if init == "mixed:0.5" else 1.0,
        lambda init, i, s: 0.5 if fail[i * 3 + s] else 1.0))
    assert not eval_analyze.rule(paired, "interpbench", SET)


def test_evaluation_analysis_refuses_incomplete():
    with pytest.raises(ValueError):
        eval_analyze.noise_runs(_eval_runs(lambda *_: 1.0, lambda *_: 1.0, drop=1), "interpbench", SET)


def test_confirmatory_rule_uses_mutant_ci_and_every_program():
    """RaspBugs (4 programs): ci_lo > 0 and no program favouring the reference, for all six."""
    def paired(ci_lo=1.0, cl_lo=-1.0, against=0):
        rows = [{"a": a, "b": b, "threshold": 1.0, "ci_lo": ci_lo, "cl_lo": cl_lo, "programs_b_better": 0}
                for a in NOISE_EVALUATION.starts() for b in ("compiled", *NOISE_EVALUATION.references)]
        rows[-1]["programs_b_better"] = against  # mixed:0.75 minus xavier
        rows.append({**rows[0], "threshold": 0.99, "ci_lo": -5.0})  # other thresholds do not count
        return pd.DataFrame(rows)
    assert NOISE_EVALUATION.confirmatory == "raspbugs"
    assert eval_analyze.rule(paired(), "raspbugs")  # cl_lo is not used on RaspBugs
    assert not eval_analyze.rule(paired(), "interpbench")  # but is on InterpBench
    assert not eval_analyze.rule(paired(against=1), "raspbugs")
    assert not eval_analyze.rule(paired(ci_lo=-0.1), "raspbugs")
    assert eval_analyze.rule(paired(ci_lo=-0.1, cl_lo=0.5), "interpbench")
    with pytest.raises(ValueError, match="comparisons"):
        eval_analyze.rule(paired().iloc[3:], "raspbugs")


def test_tracrbench_is_descriptive(monkeypatch, tmp_path):
    """The Jan 1 amendment: TracrBench runs the same sweep, over its evaluation mutants, with no rule."""
    assert NOISE_EVALUATION.descriptive == ("tracrbench",)
    assert set(NOISE_EVALUATION.benchmarks) == {"interpbench", "raspbugs", "tracrbench"}
    monkeypatch.setattr(eval_launch, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = eval_launch.commands("tracrbench", SET)
    ids = {m.job_id for m in tuning.evaluation_mutants("tracrbench")}
    assert n_mutants == len(ids) and n == len(cmds) == len(ids) * 3 * 3
    assert {arg(c, "--job-id") for c in cmds} == ids
    assert not ids & {m.job_id for m in tuning.all_tuning_mutants(TUNING)}
    assert {(arg(c, "--init"), arg(c, "--learning-rate")) for c in cmds} == {(s, f"{lr:g}") for s, lr in RATES}
    assert all(arg(c, "--out").startswith(str(tmp_path / "noise_evaluation_tracrbench") + "/") for c in cmds)
    paired = pd.DataFrame([{"a": a, "b": b, "threshold": 1.0, "ci_lo": -1.0, "cl_lo": -1.0, "programs_b_better": 9}
                           for a in NOISE_EVALUATION.starts() for b in NOISE_EVALUATION.references])
    assert eval_analyze.rule(paired, "tracrbench") is None
    assert eval_analyze.rule(paired, "raspbugs") is False


def _summary(drop=()):
    """A fake summary table: every sweep arm, compiled and GP, at both thresholds."""
    arms = ["compiled", "rescaled", *NOISE_EVALUATION.starts(), "xavier", "GP"]
    return pd.DataFrame([{"method": m, "pass1": 50.0 + i, "ci_lo": 45.0 + i, "ci_hi": 55.0 + i, "threshold": th}
                         for th in THRESHOLDS for i, m in enumerate(arms) if m not in drop])


def test_sweep_figure_points_and_guards():
    plot = load("experiments/noise_evaluation/plot.py")
    pts = plot.sweep_points(_summary(), 0.99)
    assert list(pts["alpha"]) == [0.0, *NOISE_EVALUATION.alphas, 1.0]
    assert list(pts["method"]) == ["rescaled", *NOISE_EVALUATION.starts(), "xavier"]
    assert list(pts["pass1"]) == [51.0, 52.0, 53.0, 54.0, 55.0]
    assert plot.reference_levels(_summary(), 1.0) == {"compiled": 50.0, "GP": 56.0}
    with pytest.raises(ValueError, match="mixed:0.5"):
        plot.sweep_points(_summary(drop=("mixed:0.5",)), 1.0)
    with pytest.raises(ValueError, match="GP"):
        plot.reference_levels(_summary(drop=("GP",)), 1.0)
    low = _summary().assign(ci_lo=lambda d: d["ci_lo"] - 60)  # below the floor (0)
    tie = _summary().assign(pass1=lambda d: d["pass1"].where(d["method"] != "GP", 50.0))  # GP == compiled
    texts = plot.sweep_figure({"raspbugs": tie}, 1.0).axes[0].texts
    assert sorted(t.get_text() for t in texts) == ["GBPR, compiled 50", "GP 50"]
    assert sorted(t.get_va() for t in texts) == ["bottom", "top"]  # one above, one below
    with pytest.raises(ValueError, match="floor"):
        plot.sweep_figure({"raspbugs": low}, 1.0)
    assert [plot.thr_tag(t) for t in THRESHOLDS] == ["99", "100"]


def test_sweep_figure_regenerates_the_committed_pdfs(monkeypatch, tmp_path):
    """plot.py on the committed summaries reproduces the committed PDFs byte for byte."""
    import shutil

    from rasping import tables
    from rasping.config import ARTIFACTS_DIR
    plot = load("experiments/noise_evaluation/plot.py")
    committed = [ARTIFACTS_DIR / "v2" / "figures" / f"noise_sweep_{plot.thr_tag(t)}.pdf" for t in THRESHOLDS]
    if not all(p.exists() for p in committed):
        pytest.skip("sweep figures not generated")
    (tmp_path / "v2" / "tables").mkdir(parents=True)
    for b in NOISE_EVALUATION.benchmarks:
        name = f"noise_eval_{b}_summary.csv"
        shutil.copy(ARTIFACTS_DIR / "v2" / "tables" / name, tmp_path / "v2" / "tables" / name)
    monkeypatch.setattr(tables, "ARTIFACTS_DIR", tmp_path)  # artifact_path and save_figure read it at call time
    plot.main(["--version", "v2"], standalone_mode=False)
    for p in committed:
        assert (tmp_path / "v2" / "figures" / p.name).read_bytes() == p.read_bytes()


def test_evaluation_rates_are_the_tuning_choice():
    """`NoiseEvaluationDesign.learning_rates` is the noise tuning's choice, and the search was done."""
    from rasping.results import load_runs, results_dir

    if not (results_dir("v2", NOISE_EVALUATION.tuning_experiment) / "runs.csv").exists():
        pytest.skip("noise tuning not collected")
    c, nxt = tune_analyze.choice(load_runs("v2", NOISE_EVALUATION.tuning_experiment, with_mutant_info=False))
    assert nxt is None
    assert dict(c[c["chosen"]][["init", "learning_rate"]].itertuples(index=False)) == dict(NOISE_EVALUATION.learning_rates)
