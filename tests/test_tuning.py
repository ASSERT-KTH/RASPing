"""Tuning pilot (`config.TuningPilot`): selection by hash, configs, analysis; the trainer's
cap behaviour (F52), returned validation fields (F53) and packed jobs."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from rasping import cluster, data, tuning
from rasping.benchmarks import TRACRBENCH
from rasping.config import TUNING_PILOT, TrainConfig
from rasping.losses import cross_entropy_loss
from rasping.model import compile_program
from rasping.train import Trainer


def test_tuning_mutants_are_benchmark_mutants_chosen_by_hash():
    tm = tuning.tuning_mutants()
    assert sorted(tm) == TRACRBENCH.programs() and len(tm) == 58
    ids = set()
    for program, (low, high) in tm.items():
        assert low.program == high.program == program and low.job_id != high.job_id
        assert low.mutation_order <= 2 and high.mutation_order >= 3
        assert TRACRBENCH.get(low.job_id) == low and TRACRBENCH.get(high.job_id) == high
        ids |= {low.job_id, high.job_id}
    assert len(ids) == 116
    assert tuning.tuning_mutants() == tm  # deterministic
    other = tuning.tuning_mutants("another-salt")
    assert other != tm  # the choice is the hash's, not a hand pick


def test_pilot_programs_and_mutants():
    from rasping import programs

    att = {r["name"]: r["uses_attention"] for r in programs.tracrbench_records()}
    ps = tuning.pilot_programs()
    assert len(ps) == len(set(ps)) == TUNING_PILOT.n_attention + TUNING_PILOT.n_elementwise
    assert [att[p] for p in ps] == [True] * TUNING_PILOT.n_attention + [False] * TUNING_PILOT.n_elementwise
    tm = tuning.tuning_mutants()
    assert tuning.pilot_mutants() == [tm[p][i % 2] for i, p in enumerate(ps)]


def test_configs():
    cs = tuning.configs()
    assert [c.name for c in cs] == [f"c{i}" for i in range(1, 7)]
    assert len({(c.learning_rate, c.logit_scale, c.adam_eps) for c in cs}) == 6
    c1 = cs[0]
    assert (c1.learning_rate, c1.logit_scale, c1.adam_eps) == (TrainConfig.learning_rate, 1.0, 1e-8)  # v2
    for c in cs:
        assert tuning.config_name(c.learning_rate, c.logit_scale, c.adam_eps) == c.name
        assert c.args()[1::2] == [f"{c.learning_rate:g}", f"{c.logit_scale:g}", f"{c.adam_eps:g}"]
    with pytest.raises(KeyError):
        tuning.config_name(1e-2, 1.0, 1e-8)


def test_cap_returns_the_best_validation_parameters():
    """F52 (audit S2): at the epoch cap, the trainer returns its best-validation parameters,
    as it does after an early stop, and reports their step. Validation losses are faked so
    the best epoch is the middle one."""
    model = compile_program("reverse")
    model.set_random_weights("xavier")
    X, Y = data.encode(data.load("reverse", "train")[:256], model)
    Xv, Yv = data.encode(data.load("reverse", "val")[:128], model)
    tr = Trainer(model, X, Y, cross_entropy_loss, n_epochs=3, batch_size=64, lr=1e-3,
                 X_val=Xv, Y_val=Yv, early_stopping_patience=100, progress=False)
    seen, fake = [], iter([1.0, 0.5, 0.9])
    tr._val_loss = lambda params: (seen.append(jax_leaves(params)), next(fake))[1]
    res = tr.train()
    assert not res.stopped_early and len(res.train_losses) == 3 and len(seen) == 3
    assert res.best_step == tr.early_stopper.best_step == 2 * len(X) // 64
    returned = jax_leaves(model.params)
    assert all(np.array_equal(a, b) for a, b in zip(returned, seen[1]))  # the best epoch's
    assert not all(np.array_equal(a, b) for a, b in zip(returned, seen[2]))  # not the last's


def test_scaled_runs_stop_on_the_unscaled_loss():
    """F55: early stopping monitors the unscaled validation loss, so an absolute min_delta
    means the same thing at every logit scale."""
    from rasping.losses import scaled_cross_entropy_loss

    model = compile_program("reverse")
    X, Y = data.encode(data.load("reverse", "train")[:128], model)
    kw = dict(n_epochs=1, batch_size=64, X_val=X, Y_val=Y, early_stopping_patience=5, progress=False)
    plain = Trainer(model, X, Y, cross_entropy_loss, **kw)
    scaled = Trainer(model, X, Y, scaled_cross_entropy_loss(30.0), val_loss_fn=cross_entropy_loss, **kw)
    assert float(scaled._val_loss(model.params)) == pytest.approx(float(plain._val_loss(model.params)))
    assert float(Trainer(model, X, Y, scaled_cross_entropy_loss(30.0), **kw)._val_loss(model.params)) < 1e-6


def jax_leaves(tree):
    import jax

    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


def test_repair_records_learning_rate_and_returned_validation(tmp_path):
    """F53: returned_val_* describe the saved (returned) weights on the whole validation set."""
    from rasping.repair import repair

    rec = repair("reference:reverse", tmp_path, TrainConfig(n_epochs=2, learning_rate=3e-4), "xavier", 0,
                 n_train=256, progress=False)
    assert rec.config["learning_rate"] == 3e-4
    model = compile_program("reverse")
    model.load(tmp_path / "model.npy")
    val = data.load("reverse", "val")
    errors = int((~model.exact_match(val)).sum())
    assert rec.n_val == len(val) and rec.returned_val_errors == errors
    assert rec.returned_val_acc == pytest.approx(1 - errors / len(val))
    assert 0 < errors < len(val)  # a 2-epoch Xavier run is partly right: the check is not vacuous


def test_packed_commands_run_concurrently_and_report_failures():
    t = time.time()
    out = cluster.run_commands([["sh", "-c", "sleep 1; echo a"], ["sh", "-c", "sleep 1; echo b"],
                                ["sh", "-c", "echo $XLA_PYTHON_CLIENT_PREALLOCATE"]])
    assert time.time() - t < 1.8 and "a" in out and "b" in out and "false" in out
    with pytest.raises(RuntimeError, match="1 of 2 packed commands failed") as e:
        cluster.run_commands([["sh", "-c", "exit 0"], ["sh", "-c", "echo oops; exit 3"]])
    assert "oops" in str(e.value) and "(3)" in str(e.value)
    with pytest.raises(ValueError):
        cluster.submit([["true"]], "x", dry_run=True, pack=0)
    t = time.time()  # a queue: 4 one-second commands, 2 at a time, take about 2 s
    cluster.run_commands([["sleep", "1"]] * 4, workers=2)
    assert 1.9 < time.time() - t < 2.9


def test_packed_dry_run(capsys):
    cluster.submit([["echo", str(i)] for i in range(10)], "x", container=False, dry_run=True, pack=4)
    assert "[dry run] 10 commands in 2 jobs (packed: 4 at a time per A100)" in capsys.readouterr().out
    assert cluster.PACK_QUEUE_FACTOR == 2  # 8 commands per job


def test_collect_keys_curves_by_training_settings(tmp_path):
    from rasping.results import collect

    for t in (1.0, 30.0):
        d = tmp_path / f"T{t:g}"
        d.mkdir()
        rec = {"job_id": "reference:hist", "init": "compiled", "seed": 0, "n_train": 10, "logit_scale": t,
               "adam_eps": 1e-6, "config": {"learning_rate": 1e-4}, "epoch_end_times_s": [1.0]}
        (d / "run.json").write_text(json.dumps(rec))
        np.savez(d / "curves.npz", train_losses=[0.5], train_accs=[1.0], val_losses=[0.4],
                 val_accs=[t / 100], selected_test_accs=[1.0])
    collect(tmp_path, tmp_path / "out")
    vc = pd.read_csv(tmp_path / "out" / "val_curves.csv.gz")
    assert sorted(vc["logit_scale"]) == [1.0, 30.0] and vc.groupby("logit_scale")["val_acc"].size().max() == 1


def test_summaries():
    runs = pd.DataFrame({
        "init": ["compiled"] * 2 + ["xavier"], "cfg_learning_rate": [1e-4, 1e-4, 3e-5],
        "logit_scale": [1.0, 1.0, TUNING_PILOT.on_level[0]], "adam_eps": [1e-8, 1e-8, TUNING_PILOT.on_level[1]],
        "returned_val_acc": [1.0, 0.98, 1.0], "test_accuracy": [1.0, 0.995, 0.9],
        "n_epochs": [10_000, 50, 20], "cfg_n_epochs": [10_000] * 3, "stopped_early": [False, True, True],
        "wall_time_s": [3600.0, 1800.0, 360.0]})
    s = tuning.pilot_summary(runs).set_index(["init", "config"])
    assert s.loc[("compiled", "c1"), "val_pass"] == 0.5 and s.loc[("compiled", "c1"), "test_99"] == 1.0
    assert s.loc[("compiled", "c1"), "capped"] == 0.5 and s.loc[("xavier", "c4"), "test_100"] == 0.0

    cal = pd.DataFrame({"job_id": ["reference:a", "reference:b"], "init": "compiled", "seed": 0,
                        "logit_scale": 30.0, "adam_eps": 1e-6, "returned_val_acc": [1.0, 1.0],
                        "test_accuracy": [1.0, 0.5], "n_epochs": [60, 100]})
    vc = pd.DataFrame({"job_id": ["reference:a"] * 2 + ["reference:b"] * 2, "init": "compiled", "seed": 0,
                       "logit_scale": 30.0, "adam_eps": 1e-6, "val_acc": [1.0, 0.995, 1.0, 0.2]})
    out = tuning.calibration_survival(cal, vc).iloc[0]
    assert (out["runs"], out["survive"], out["test_100"]) == (2, 1, 1)


def test_packed_jobs_skip_finished_runs(tmp_path):
    done, todo = tmp_path / "done", tmp_path / "todo"
    done.mkdir()
    (done / "run.json").write_text("{}")
    out = cluster.run_commands([["sh", "-c", f"touch {done}/ran", "--out", str(done)],
                                ["sh", "-c", f"mkdir -p {todo} && touch {todo}/ran", "--out", str(todo)]])
    assert "skipped (finished)" in out and not (done / "ran").exists() and (todo / "ran").exists()
