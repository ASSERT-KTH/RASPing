"""Tuning pilot (`config.TuningPilot`): selection by hash, configs, analysis; the trainer's
cap behaviour (F52), returned validation fields (F53) and packed jobs."""

import dataclasses
import json
import time

import numpy as np
import pandas as pd
import pytest

from rasping import cluster, data, tuning
from rasping.benchmarks import TRACRBENCH
from rasping.config import THRESHOLDS, TUNING, TUNING_PILOT, TrainConfig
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
    tm = tuning.tuning_mutants(history=True)  # the pilots were drawn before F59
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


def test_early_stopping_on_errors_then_loss():
    """F56: the returned parameters have the fewest errors (ties: lowest loss); training goes
    on while either the errors or the loss improve."""
    from rasping.train import EarlyStopping

    es = EarlyStopping(patience=2, min_delta=1e-4)
    assert not es(1.0, "a", 1, errors=5)
    assert not es(2.0, "b", 2, errors=3)  # fewer errors, higher loss: selected, progress
    assert (es.best_params, es.best_errors, es.counter) == ("b", 3, 0)
    assert not es(0.5, "c", 3, errors=4)  # lowest loss so far, more errors: progress, not selected
    assert (es.best_params, es.counter) == ("b", 0)
    assert not es(1.9, "d", 4, errors=3)  # equal errors, lower loss than b: selected, but the
    assert (es.best_params, es.best_step, es.counter) == ("d", 4, 1)  # loss is not a new low
    assert es(0.6, "e", 5, errors=6)  # no progress twice: stop
    assert es.best_params == "d"


def test_errors_rising_before_falling_do_not_stop_training():
    """The case the stage-0 review found: errors lowest at the first check, then near 100%
    wrong while the loss falls, then 0. Training must go on and return the 0-error weights."""
    from rasping.train import EarlyStopping

    es = EarlyStopping(patience=3, min_delta=1e-4)
    checks = [(2.33, 4561)] + [(2.33 - 0.01 * k, 4999) for k in range(1, 20)] + [(1.0, 0)]
    stopped = [es(loss, f"p{k}", k, errors=e) for k, (loss, e) in enumerate(checks)]
    assert not any(stopped) and es.best_params == "p20" and es.best_errors == 0


def test_trainer_returns_the_fewest_error_parameters():
    """F56: with selection='val_errors' the returned parameters are those of the check with
    the fewest validation errors, even when a later check has a lower validation loss."""
    model = compile_program("reverse")
    model.set_random_weights("xavier")
    X, Y = data.encode(data.load("reverse", "train")[:256], model)
    Xv, Yv = data.encode(data.load("reverse", "val")[:100], model)
    tr = Trainer(model, X, Y, cross_entropy_loss, n_epochs=3, batch_size=64, lr=1e-3, X_val=Xv, Y_val=Yv,
                 early_stopping_patience=100, progress=False, selection="val_errors")
    seen, losses, accs = [], iter([1.0, 0.9, 0.5]), iter([0.5, 0.97, 0.9])
    tr._val_loss = lambda params: (seen.append(jax_leaves(params)), next(losses))[1]
    real_accuracy = model.accuracy
    model.accuracy = lambda X_, Y_, params=None: next(accs) if X_ is Xv else real_accuracy(X_, Y_, params)
    res = tr.train()
    assert tr.early_stopper.best_errors == 3 and res.best_step == 2 * len(X) // 64
    assert all(np.array_equal(a, b) for a, b in zip(jax_leaves(model.params), seen[1]))
    with pytest.raises(ValueError):
        Trainer(model, X, Y, cross_entropy_loss, selection="val_acc")


def test_repair_selects_on_errors_by_default():
    assert TrainConfig.selection == "val_errors"
    from click.testing import CliRunner

    from rasping.repair import main

    help_text = CliRunner().invoke(main, ["--help"]).output
    assert "--selection" in help_text and "val_errors" in help_text


def test_pilot2_commands_and_collect_keys(tmp_path):
    """F56 wiring: the rerun passes --selection and writes to its own stage; collected curves
    of runs differing only in selection stay apart (old runs count as val_loss)."""
    import importlib.util

    from rasping.config import REPO_ROOT
    from rasping.results import collect

    spec = importlib.util.spec_from_file_location("tuning_launch", REPO_ROOT / "experiments/tuning/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for c in mod.commands("pilot")[0]:
        assert c[c.index("--selection") + 1] == TUNING_PILOT.selection == "val_errors"
        assert f"/tuning/{TUNING_PILOT.stage}/" in c[c.index("--out") + 1]
    for sel in (None, "val_errors"):
        d = tmp_path / str(sel)
        d.mkdir()
        cfg = {"learning_rate": 1e-4, **({"selection": sel} if sel else {})}
        rec = {"job_id": "x", "init": "xavier", "seed": 0, "n_train": 10, "logit_scale": 1.0,
               "adam_eps": 1e-8, "config": cfg, "epoch_end_times_s": [1.0]}
        (d / "run.json").write_text(json.dumps(rec))
        np.savez(d / "curves.npz", train_losses=[0.5], train_accs=[1.0], val_losses=[0.4], val_accs=[0.5])
    collect(tmp_path, tmp_path / "out")
    vc = pd.read_csv(tmp_path / "out" / "val_curves.csv.gz")
    assert sorted(vc["selection"]) == ["val_errors", "val_loss"]


def test_errors_mode_never_stops_before_the_loss_rule():
    """F56: every check the loss-only rule counts as progress is progress with errors too, so
    a run stops no earlier than in v2 (a slow loss decrease, < min_delta per check, adds up)."""
    from rasping.train import EarlyStopping

    rng = np.random.default_rng(0)
    for _ in range(50):
        losses = np.cumsum(rng.normal(-3e-5, 1e-4, 300)) + 2.0
        errors = rng.integers(0, 50, 300)
        old, new = EarlyStopping(20, 1e-4), EarlyStopping(20, 1e-4)
        stop_old = next((k for k, v in enumerate(losses) if old(v)), 300)
        stop_new = next((k for k, (v, e) in enumerate(zip(losses, errors)) if new(v, errors=int(e))), 300)
        assert stop_new >= stop_old


def _tuning_launcher():
    import importlib.util

    from rasping.config import REPO_ROOT

    spec = importlib.util.spec_from_file_location("tuning_launch", REPO_ROOT / "experiments/tuning/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tuning_design_commands(tmp_path, monkeypatch):
    """F57: the pre-registered grid is every tuning mutant x start x learning rate at T=1, eps
    1e-8, with F56 selection, in its own stage; finished runs are skipped."""
    mod = _tuning_launcher()
    monkeypatch.setattr(mod, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = mod.commands()
    n_runs = 116 * 3 * len(TUNING.learning_rates)
    assert n_mutants == 116 and n == len(cmds) == n_runs
    assert TUNING.salt == TUNING_PILOT.salt and TUNING.stage not in ("pilot", TUNING_PILOT.stage)
    assert TrainConfig.learning_rate in TUNING.learning_rates
    arg = lambda c, k: c[c.index(k) + 1]
    assert {arg(c, "--job-id") for c in cmds} == {m.job_id for m in tuning.all_tuning_mutants()}
    assert {(arg(c, "--learning-rate"), arg(c, "--logit-scale"), arg(c, "--adam-eps")) for c in cmds} == {
        (f"{lr:g}", "1", "1e-08") for lr in TUNING.learning_rates}
    assert {arg(c, "--selection") for c in cmds} == {"val_errors"}
    assert {arg(c, "--init") for c in cmds} == set(TUNING.starts)
    outs = [arg(c, "--out") for c in cmds]
    assert len(set(outs)) == n_runs and all(f"/tuning/{TUNING.stage}/" in o for o in outs)
    # the first packed queue (16 commands) mixes programs
    jobs = {m.job_id: m.program for m in tuning.all_tuning_mutants()}
    assert len({jobs[arg(c, "--job-id")] for c in cmds[:16]}) == 8
    first = tmp_path.joinpath(*outs[0].split(str(tmp_path) + "/")[1].split("/"))
    first.mkdir(parents=True)
    (first / "run.json").write_text("{}")
    assert len(mod.commands()[0]) == n_runs - 1
    # a run under a dropped duplicate's id counts as done (F59)
    kept = next(m for m in tuning.all_tuning_mutants() if m.job_id.startswith("bf34193f"))
    dropped = next(m.job_id for m in TRACRBENCH.mutants(history=True) if m.job_id.startswith("e142c9f1"))
    out = next(o for o in outs if f"/{kept.job_id}/" in o).replace(kept.job_id, dropped)
    tmp_path.joinpath(*out.split(str(tmp_path) + "/")[1].split("/")).mkdir(parents=True)
    tmp_path.joinpath(*out.split(str(tmp_path) + "/")[1].split("/"), "run.json").write_text("{}")
    assert len(mod.commands()[0]) == n_runs - 2


def _choice_runs(scores):
    """Fake collected runs: scores[(init, lr)] = (val_100, val_99, epochs) over the tuning mutants."""
    ids = [m.job_id for m in tuning.all_tuning_mutants()]
    rows = []
    for (init, lr), (v100, v99, ep) in scores.items():
        for i, j in enumerate(ids):
            acc = 1.0 if i < v100 else (THRESHOLDS[0] if i < v99 else 0.5)
            rows.append({"job_id": j, "init": init, "seed": TUNING.seed, "cfg_learning_rate": lr,
                         "logit_scale": 1.0, "adam_eps": 1e-8, "cfg_selection": "val_errors",
                         "returned_val_acc": acc, "returned_val_errors": 0 if acc == 1.0 else 3,
                         "n_epochs": ep, "test_accuracy": 0.0})
    return pd.DataFrame(rows)


THREE = dataclasses.replace(TUNING, learning_rates=TUNING.learning_rates[:3])


def test_learning_rate_choice_follows_the_registered_order():
    a, b, c = THREE.learning_rates
    scores = {
        # compiled: most val_100 wins although it is slower and worse at 99%
        ("compiled", a): (90, 100, 900), ("compiled", b): (91, 92, 2000), ("compiled", c): (90, 116, 100),
        # rescaled: val_100 tied, val_99 decides
        ("rescaled", a): (100, 101, 100), ("rescaled", b): (100, 110, 900), ("rescaled", c): (100, 105, 100),
        # xavier: tied on both, epochs then the smallest lr decide
        ("xavier", a): (100, 110, 600), ("xavier", b): (100, 110, 500), ("xavier", c): (100, 110, 500),
    }
    out = tuning.choose_learning_rates(_choice_runs(scores), THREE)
    chosen = dict(out[out["chosen"]][["init", "learning_rate"]].itertuples(index=False))
    assert chosen == {"compiled": b, "rescaled": b, "xavier": b}
    assert out["chosen"].sum() == 3
    # test accuracy never matters
    runs = _choice_runs(scores)
    runs.loc[(runs["init"] == "xavier") & (runs["cfg_learning_rate"] == c), "test_accuracy"] = 1.0
    out2 = tuning.choose_learning_rates(runs, THREE)
    assert out2["chosen"].tolist() == out["chosen"].tolist()


def test_learning_rate_choice_needs_the_whole_grid():
    scores = {(i, lr): (100, 100, 500) for i in TUNING.starts for lr in TUNING.learning_rates}
    runs = _choice_runs(scores)
    with pytest.raises(ValueError, match="expected one run"):
        tuning.choose_learning_rates(runs.iloc[1:])
    # runs of other settings (a pilot's T=100, val_loss selection) are ignored, not counted
    extra = runs.copy()
    extra["logit_scale"] = 100.0
    other = runs.copy()
    other["cfg_selection"] = np.nan
    out = tuning.choose_learning_rates(pd.concat([runs, extra, other]))
    assert (out["runs"] == 116).all()
    # a run of another mutant in place of a tuning mutant
    swapped = runs.copy()
    swapped.loc[0, "job_id"] = "not-a-tuning-mutant"
    with pytest.raises(ValueError, match="expected one run"):
        tuning.choose_learning_rates(swapped)
    # runs with other training defaults (e.g. a changed patience) in the grid
    mixed = runs.assign(cfg_early_stopping_patience=500)
    mixed.loc[0, "cfg_early_stopping_patience"] = 50
    with pytest.raises(ValueError, match="mixes training settings"):
        tuning.choose_learning_rates(mixed)
    tuning.choose_learning_rates(runs.assign(cfg_early_stopping_patience=500))



def test_edge_rule_extends_until_the_choice_is_interior():
    """F58: the grid grows by the next extension rate while a start's choice is its largest rate."""
    grid = TUNING.learning_rates
    scores = {(i, lr): (100, 100, 500) for i in TUNING.starts for lr in grid}
    scores[("compiled", grid[-1])] = (110, 110, 500)  # compiled peaks at the largest rate
    out = tuning.choose_learning_rates(_choice_runs(scores))
    assert tuning.next_extension(out) == TUNING.extension_rates[0] > max(grid)
    scores[("compiled", grid[-1])] = (100, 100, 500)  # every start peaks inside: done
    scores[("compiled", grid[-2])] = (110, 110, 500)
    assert tuning.next_extension(tuning.choose_learning_rates(_choice_runs(scores))) is None
    # with the extensions used up, the choice stands at the edge
    last = dataclasses.replace(TUNING, learning_rates=grid + TUNING.extension_rates)
    scores = {(i, lr): (100, 100, 500) for i in TUNING.starts for lr in last.learning_rates}
    scores[("xavier", last.learning_rates[-1])] = (116, 116, 500)
    out = tuning.choose_learning_rates(_choice_runs(scores), last)
    assert tuning.next_extension(out, last) is None
    assert out[out["chosen"] & (out["init"] == "xavier")]["learning_rate"].item() == max(last.learning_rates)


def test_tuning_mutants_are_benchmark_mutants_after_f59():
    """F59: tuning mutants are drawn from the rebuilt benchmark. Two tuning mutants drawn
    before the rule (e142c9f1, c2294458) left it; their source is a new tuning mutant's."""
    ids = {m.job_id for m in tuning.all_tuning_mutants()}
    assert len(ids) == 116 and all(TRACRBENCH.in_benchmark(j) for j in ids)
    old = {m.job_id for v in tuning.tuning_mutants(history=True).values() for m in v}
    assert len(ids & old) == 63
    for o, n in {"e142c9f1": "bf34193f", "c2294458": "3469e118"}.items():
        o = next(j for j in old if j.startswith(o))
        assert not TRACRBENCH.in_benchmark(o) and TRACRBENCH.duplicate_of(o).startswith(n)
        assert TRACRBENCH.duplicate_of(o) in ids
        a, b = TRACRBENCH.get(o), TRACRBENCH.get(TRACRBENCH.duplicate_of(o))
        assert (a.program, a.source) == (b.program, b.source)


def test_runs_of_a_dropped_duplicate_count_for_its_kept_mutant():
    """F59: runs under a dropped duplicate's id (as e142c9f1 and c2294458 were run) count as
    runs of the kept mutant; a run under both ids is a duplicate run and is refused."""
    scores = {(i, lr): (100, 100, 500) for i in TUNING.starts for lr in TUNING.learning_rates}
    runs = _choice_runs(scores)
    kept = {TRACRBENCH.duplicate_of(m.job_id): m.job_id for m in TRACRBENCH.mutants(history=True)
            if TRACRBENCH.duplicate_of(m.job_id) in set(runs["job_id"])}
    assert len(kept) >= 2  # at least e142c9f1 and c2294458
    old = runs.replace({"job_id": kept})  # the runs under the dropped ids, as they were run
    assert set(old["job_id"]) & set(kept.values()) == set(kept.values())
    assert tuning.choose_learning_rates(old)["runs"].eq(116).all()
    with pytest.raises(ValueError, match="expected one run"):
        tuning.choose_learning_rates(pd.concat([runs, old[old["job_id"].isin(kept.values())]]))
    # runs of other mutants (an evaluation mutant, an id in no manifest) do not count
    ev = tuning.evaluation_mutants()[0].job_id
    other = pd.concat([runs.iloc[:15].assign(job_id=ev, returned_val_errors=5, returned_val_acc=0.0),
                       runs.iloc[:15].assign(job_id="nowhere", returned_val_errors=5, returned_val_acc=0.0)])
    a = tuning.choose_learning_rates(runs)
    b = tuning.choose_learning_rates(pd.concat([runs, other]))
    assert a.equals(b)


def test_evaluation_mutants_and_pilot_selection():
    """F59: TracrBench evaluation = the benchmark minus every mutant tuned on (same program and
    source as a tuning mutant, one drawn before the rule, or a pilot mutant): 1,014. The pilots
    keep their pre-rule selection (e142c9f1 included)."""
    ev = tuning.evaluation_mutants()
    seen = [*tuning.all_tuning_mutants(), *[m for v in tuning.tuning_mutants(history=True).values() for m in v],
            *tuning.pilot_mutants()]
    assert {(m.program, m.source) for m in ev}.isdisjoint({(m.program, m.source) for m in seen})
    assert len(ev) == 1014 and len({m.job_id for m in ev} | {m.job_id for m in tuning.all_tuning_mutants()}) == 1130
    assert len(tuning.evaluation_mutants("raspbugs")) == 805
    pilot = [m.job_id[:8] for m in tuning.pilot_mutants()]
    assert "e142c9f1" in pilot and len(pilot) == 8