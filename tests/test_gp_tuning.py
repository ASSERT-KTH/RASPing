"""The pre-registered GP tuning (`config.GPTuningDesign`, F60): grid, launcher, choice, edges."""

import dataclasses
import importlib.util

import pandas as pd
import pytest

from rasping import tuning
from rasping.config import BASELINE_BUDGET, GP_TUNING, REPO_ROOT, THRESHOLDS


def _launcher():
    spec = importlib.util.spec_from_file_location("gp_tuning_launch", REPO_ROOT / "experiments/gp_tuning/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grid_and_launcher_commands():
    grid = tuning.gp_configs()
    assert len(grid) == 15 and tuple(GP_TUNING.v1_setting) in grid
    assert GP_TUNING.budget == BASELINE_BUDGET and GP_TUNING.seed == 0
    mod = _launcher()
    cmds, n = mod.commands()
    assert n == 116 * 15
    ids = {m.job_id for m in tuning.all_tuning_mutants()}
    outs = set()
    for c in cmds:
        a = dict(zip(c[2::2], c[3::2]))
        assert a["--method"] == "gp" and a["--job-id"] in ids and a["--budget"] == str(GP_TUNING.budget)
        assert a["--seed"] == "0" and a["--eval-timeout"] == str(GP_TUNING.eval_timeout)
        assert a["--out"] == str(mod.record_path(a["--job-id"], int(a["--population-size"]), int(a["--tournament-k"])))
        outs.add(a["--out"])
    assert len(outs) == len(cmds)  # one record per (mutant, config)


def _runs(score):
    """One run per tuning mutant and config; `score(p, k, i)` -> (val_acc, num_programs)."""
    ids = [m.job_id for m in tuning.all_tuning_mutants()]
    rows = []
    for p, k in tuning.gp_configs():
        for i, j in enumerate(ids):
            v, n = score(p, k, i)
            rows.append({"job_id": j, "population_size": p, "tournament_k": k, "budget": GP_TUNING.budget,
                         "seed": GP_TUNING.seed, "eval_timeout": GP_TUNING.eval_timeout, "val_acc": v,
                         "num_programs": n, "test_acc": v, "num_killed": 0})
    return pd.DataFrame(rows)


def test_choice_order_and_ties():
    # (1) most val == 1 wins, whatever the other criteria
    runs = _runs(lambda p, k, i: (1.0 if (p, k) == (64, 3) and i < 60 or i < 50 else 0.995, 5000))
    c = tuning.choose_gp(runs)
    assert c["chosen"].sum() == 1 and tuple(c.loc[c["chosen"], ["population_size", "tournament_k"]].iloc[0]) == (64, 3)
    # (3) fewer programs breaks a tie on (1) and (2)
    runs = _runs(lambda p, k, i: (1.0 if i < 50 else 0.0, 100 if (p, k) == (32, 5) else 200))
    c = tuning.choose_gp(runs)
    assert tuple(c.loc[c["chosen"], ["population_size", "tournament_k"]].iloc[0]) == (32, 5)
    # (4) a full tie keeps the v1 setting
    c = tuning.choose_gp(_runs(lambda p, k, i: (1.0 if i < 50 else 0.0, 5000)))
    assert tuple(c.loc[c["chosen"], ["population_size", "tournament_k"]].iloc[0]) == GP_TUNING.v1_setting
    # a missing validation accuracy (timeout) counts as not repaired; test accuracy is never used
    runs = _runs(lambda p, k, i: (1.0 if i < 50 else 0.0, 5000))
    runs.loc[(runs["population_size"] == 16) & (runs["tournament_k"] == 3) & (runs.index % 116 == 0), "val_acc"] = None
    runs["test_acc"] = 1.0
    c = tuning.choose_gp(runs)
    assert tuple(c.loc[c["chosen"], ["population_size", "tournament_k"]].iloc[0]) == (8, 2)
    assert c["val_99"].min() == 49 and (c["test_100"] == 116).all()
    assert THRESHOLDS == (0.99, 1.0)


def test_choice_refuses_incomplete_or_killed_and_ignores_other_runs():
    runs = _runs(lambda p, k, i: (1.0 if i < 50 else 0.0, 5000))
    with pytest.raises(ValueError, match="expected one run"):
        tuning.choose_gp(runs.iloc[1:])
    with pytest.raises(ValueError, match="expected one run"):
        tuning.choose_gp(pd.concat([runs, runs.iloc[:1]]))
    killed = runs.copy()
    killed.loc[0, "num_killed"] = 2
    with pytest.raises(ValueError, match="killed"):
        tuning.choose_gp(killed)
    killed["mem_limit_gb"] = 32.0
    with pytest.raises(ValueError, match="killed"):
        tuning.choose_gp(killed)
    killed.loc[0, "mem_limit_gb"] = GP_TUNING.kill_limit_gb  # killed at the limit: unbuildable, accepted
    assert tuning.choose_gp(killed).equals(tuning.choose_gp(runs))
    ev = tuning.evaluation_mutants()[0].job_id
    other = pd.concat([runs.iloc[:15].assign(job_id=ev, val_acc=1.0),
                       runs.iloc[:15].assign(seed=1, val_acc=1.0),
                       runs.iloc[:15].assign(budget=1000, val_acc=1.0)])
    assert tuning.choose_gp(runs).equals(tuning.choose_gp(pd.concat([runs, other])))


def _chosen(c):
    return tuple(c.loc[c["chosen"], ["population_size", "tournament_k"]].iloc[0])


def test_choice_criterion_two_and_test_never_used():
    # (1) ties at 50; (2) decides: (64, 5) has 10 more at >= 0.99, but the worst test accuracy
    runs = _runs(lambda p, k, i: (1.0 if i < 50 else (0.995 if (p, k) == (64, 5) and i < 60 else 0.5), 5000))
    runs["test_acc"] = [0.0 if (p, k) == (64, 5) else 1.0 for p, k in zip(runs.population_size, runs.tournament_k)]
    c = tuning.choose_gp(runs)
    assert _chosen(c) == (64, 5) and c.loc[c["chosen"], "val_99"].item() == 60
    # test accuracy high where validation is low does not move the choice
    runs = _runs(lambda p, k, i: (1.0 if (p, k) == (32, 2) and i < 51 or i < 50 else 0.0, 5000))
    runs["test_acc"] = [1.0 if (p, k) == (8, 5) else 0.0 for p, k in zip(runs.population_size, runs.tournament_k)]
    assert _chosen(tuning.choose_gp(runs)) == (32, 2)
    # a full tie without the v1 setting: smallest population first, then smallest tournament
    runs = _runs(lambda p, k, i: (1.0 if (p, k) in ((8, 5), (16, 2)) and i < 60 else 0.0, 5000))
    assert _chosen(tuning.choose_gp(runs)) == (8, 5)


def test_validation_failures_rerun_or_count_as_not_repaired():
    runs = _runs(lambda p, k, i: (1.0 if i < 50 else 0.0, 5000))
    runs["val_error"] = None
    for kind in ("killed", "timeout"):
        bad = runs.copy()
        bad.loc[0, ["val_acc", "val_error"]] = [None, kind]
        with pytest.raises(ValueError, match="killed or timed out"):
            tuning.choose_gp(bad)
    at_limit = runs.assign(mem_limit_gb=float(GP_TUNING.kill_limit_gb))
    at_limit.loc[0, ["val_acc", "val_error"]] = [None, "killed"]
    tuning.choose_gp(at_limit)  # killed at the limit counts as not repaired
    at_limit.loc[0, "val_error"] = "timeout"
    with pytest.raises(ValueError, match="killed or timed out"):
        tuning.choose_gp(at_limit)
    ok = runs.copy()
    ok.loc[0, ["val_acc", "val_error"]] = [None, "no_program"]
    c = tuning.choose_gp(ok)
    assert c.loc[(c.population_size == ok.loc[0, "population_size"]) & (c.tournament_k == ok.loc[0, "tournament_k"]), "val_100"].item() == 49


def test_edge_rule():
    def chosen(p, k):
        return tuning.choose_gp(_runs(lambda pp, kk, i: (1.0 if (pp, kk) == (p, k) else 0.0, 5000)))

    assert tuning.next_gp_extension(chosen(32, 3)) is None
    assert tuning.next_gp_extension(chosen(128, 3)) is None  # 128 is the upper edge
    assert tuning.next_gp_extension(chosen(32, 2)) is None  # 2 is the smallest tournament that selects
    assert tuning.next_gp_extension(chosen(8, 3)) == {"population_size": 4}
    assert tuning.next_gp_extension(chosen(32, 5)) == {"tournament_k": 8}
    assert tuning.next_gp_extension(chosen(8, 5)) == {"population_size": 4}  # corner: population first
    assert tuning.next_gp_extension(chosen(128, 5)) == {"tournament_k": 8}
    # after the extensions: 4 at the bottom, 8 at the top are used up
    ext = dataclasses.replace(GP_TUNING, population_sizes=(4, 8, 16, 32, 64, 128), tournament_ks=(2, 3, 5, 8))
    rows = [{"job_id": j, "population_size": p, "tournament_k": k, "budget": ext.budget, "seed": ext.seed,
             "eval_timeout": ext.eval_timeout, "val_acc": 1.0 if (p, k) == (4, 8) else 0.0, "num_programs": 5000,
             "test_acc": 0.0, "num_killed": 0}
            for p, k in tuning.gp_configs(ext) for j in (m.job_id for m in tuning.all_tuning_mutants())]
    c = tuning.choose_gp(pd.DataFrame(rows), ext)
    assert _chosen(c) == (4, 8) and tuning.next_gp_extension(c, ext) is None


def test_run_writes_a_record_when_gp_finds_no_program(tmp_path, monkeypatch):
    """GP `failed_to_initialize` has no best_source: the record is still written (val_error
    "no_program"), so the tuning grid can complete."""
    from click.testing import CliRunner

    spec = importlib.util.spec_from_file_location("baseline_run", REPO_ROOT / "experiments/symbolic_baselines/run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    m = tuning.all_tuning_mutants()[0]
    monkeypatch.setattr(run.gp, "run_gp_for_mutant", lambda *a, **k: {
        "status": "failed_to_initialize", "num_programs": 320, "num_compile_failures": 320,
        "num_timeouts": 0, "num_killed": 0, "program_history": [], "job_id": m.job_id})
    out = tmp_path / "r.json"
    res = CliRunner().invoke(run.main, ["--method", "gp", "--job-id", m.job_id, "--out", str(out)])
    assert res.exit_code == 0, res.output
    import json
    rec = json.loads(out.read_text())
    assert rec["val_acc"] is None and rec["val_error"] == "no_program"
