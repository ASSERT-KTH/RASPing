"""The noise pilot (`config.NoisePilot`, F63): dev mutants, launcher and analysis."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from rasping.benchmarks import BENCHMARKS, get_mutant
from rasping.config import NOISE_PILOT, REPO_ROOT, THRESHOLDS
from rasping.results import mutant_table


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), REPO_ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


launch = load("experiments/noise_pilot/launch.py")
analyze = load("experiments/noise_pilot/analyze.py")
build = load("experiments/noise_pilot/build_devset.py")


def test_arms():
    arms = NOISE_PILOT.arms()
    assert arms[:4] == [("rescaled", 3e-4), ("xavier", 1e-3), ("rescaled", 1e-3), ("xavier", 3e-4)]
    assert len(arms) == 4 + len(NOISE_PILOT.alphas) * len(NOISE_PILOT.learning_rates) == 10
    # every mixed rate has both starts at that rate as references (rate not confounded)
    for _, lr in arms[4:]:
        assert {("rescaled", lr), ("xavier", lr)} <= set(arms[:4])
    assert {lr for _, lr in arms} == {3e-4, 1e-3}


def test_dev_mutants_are_fresh():
    """5 per program, one per mutation order where the program has it, none a benchmark,
    pre-F59 or tuning mutant, by id or by (program, source); `get_mutant` finds them."""
    ms = launch.dev_mutants()
    assert len(ms) == 125 and len({m.job_id for m in ms}) == 125
    by_prog = pd.Series([m.program for m in ms]).value_counts()
    assert set(by_prog) == {5} and len(by_prog) == len(NOISE_PILOT.programs) == 25
    assert ("interpbench", "case_14") not in NOISE_PILOT.programs  # F62
    for name in {b for b, _ in NOISE_PILOT.programs}:
        b = BENCHMARKS[name]
        used = b.mutants() + b.mutants(history=True)
        ids, sources = {m.job_id for m in used}, {(m.program, m.source) for m in used}
        dev = b.dev_mutants()
        assert dev and not ({m.job_id for m in dev} & ids)
        assert not ({(m.program, m.source) for m in dev} & sources)
        assert not ({m.job_id for m in dev} & {m.job_id for m in b.mutants()})  # never listed as benchmark
        table = pd.read_csv(b.manifest.parent / "mutants.csv.gz").set_index("job_id")
        for m in dev:
            t = table.loc[m.job_id]
            assert t["status"] == "BUGGY_MODEL" and bool(t["representable"]) and pd.isna(t["duplicate_of"])
            assert not bool(t["selected"]) and get_mutant(m.job_id) == m
    orders = pd.DataFrame({"p": [m.program for m in ms], "o": [m.mutation_order for m in ms]})
    full = orders.groupby("p")["o"].nunique()
    assert (full >= 4).all()  # nearly every program has every order


def test_duplicate_of_is_none_for_dev_mutants():
    for name in {b for b, _ in NOISE_PILOT.programs}:
        b = BENCHMARKS[name]
        assert all(b.duplicate_of(m.job_id) is None for m in b.dev_mutants())


def test_dev_mutants_do_not_enter_the_mutant_table():
    ids = set(mutant_table()["job_id"])
    assert not ({m.job_id for m in launch.dev_mutants()} & ids)


def test_candidates_drop_duplicate_groups_with_a_used_record():
    t = pd.DataFrame({"job_id": ["a", "b", "c", "d"], "program": ["p"] * 4, "mutation_order": [1, 2, 1, 1],
                      "status": ["BUGGY_MODEL"] * 4, "representable": [True] * 4,
                      "duplicate_of": [None, "a", None, None], "selected": [False, False, True, False]})
    # b (a duplicate of a) was used before F59, so a's group is used: a goes; c is selected; d stays
    assert list(build.candidates(t, {"b"})["job_id"]) == ["d"]
    assert list(build.candidates(t, set())["job_id"]) == ["a", "d"]


def test_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = launch.commands()
    assert (n, n_mutants, len(cmds)) == (3750, 125, 3750)
    keys = {(c[c.index("--job-id") + 1], c[c.index("--init") + 1], c[c.index("--learning-rate") + 1],
             c[c.index("--seed") + 1]) for c in cmds}
    assert len(keys) == 3750
    assert {k[1] for k in keys} == {"rescaled", "xavier", "mixed:0.25", "mixed:0.5", "mixed:0.75"}
    assert {(k[1], k[2]) for k in keys if not k[1].startswith("mixed")} == {
        ("rescaled", "0.0003"), ("xavier", "0.001"), ("rescaled", "0.001"), ("xavier", "0.0003")}
    assert all(c[c.index("--selection") + 1] == NOISE_PILOT.selection for c in cmds)
    out = cmds[0][cmds[0].index("--out") + 1]
    assert out.startswith(str(tmp_path / "noise_pilot")) and ":" not in out.split("/")[-1]
    # a finished run is skipped
    c = cmds[0]
    arg = lambda flag: c[c.index(flag) + 1]  # noqa: E731
    d = launch.run_dir(get_mutant(arg("--job-id")).program, arg("--job-id"), arg("--init"),
                       float(arg("--learning-rate")), int(arg("--seed")))
    assert str(d) == arg("--out")
    d.mkdir(parents=True)
    (d / "run.json").write_text("{}")
    assert len(launch.commands()[0]) == 3749


def fake_runs(drop=0):
    rng = np.random.default_rng(0)
    rows = []
    for m in launch.dev_mutants():
        for init, lr in NOISE_PILOT.arms():
            for s in NOISE_PILOT.seeds:
                rows.append({"job_id": m.job_id, "init": init, "cfg_learning_rate": lr, "seed": s,
                             "cfg_selection": NOISE_PILOT.selection, "logit_scale": NOISE_PILOT.logit_scale,
                             "adam_eps": NOISE_PILOT.adam_eps,
                             "test_accuracy": 1.0 if init.startswith("mixed") else float(rng.choice([1.0, 0.995, 0.5]))})
    # runs the pilot must ignore: another rate, another seed
    rows.append({**rows[0], "cfg_learning_rate": 1e-4})
    rows.append({**rows[0], "seed": 7})
    df = pd.DataFrame(rows)
    return df.iloc[drop:] if drop else df


def test_pilot_runs_and_tables():
    runs = analyze.pilot_runs(fake_runs())
    assert len(runs) == 3750 and runs["program"].notna().all() and runs["mutation_order"].notna().all()
    for th in THRESHOLDS:
        s, p, pp = analyze.tables(runs, th)
        s = s.set_index("method")
        assert s.loc["mixed:0.5@0.0003", "pass1"] == 100
        assert s.loc["rescaled@0.0003", "pass1"] < 100
        assert len(p) == 6 * 4 and (p["diff"] > 0).all()
        assert pp.shape[0] == 25


def test_pilot_runs_refuses_incomplete():
    with pytest.raises(ValueError):
        analyze.pilot_runs(fake_runs(drop=1))
