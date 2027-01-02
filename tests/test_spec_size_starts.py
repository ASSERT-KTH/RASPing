"""The specification-size study of the starts (SpecSizeDesign) and BFS in the tuned evaluation."""

import importlib.util
from collections import Counter

from rasping import tuning
from rasping.config import EVALUATION, NOISE_EVALUATION, REPO_ROOT, SPEC_SIZE
from rasping.results import REPAIR_EXPERIMENTS


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_"), REPO_ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_design():
    assert SPEC_SIZE.starts == ("rescaled", "mixed:0.25", "xavier")
    assert SPEC_SIZE.reused_size not in SPEC_SIZE.sizes
    assert SPEC_SIZE.reused_size // 8 == 5000  # the tuned evaluation's validation size
    assert SPEC_SIZE.seed in EVALUATION.seeds and SPEC_SIZE.seed in NOISE_EVALUATION.seeds
    assert SPEC_SIZE.learning_rate("rescaled") == dict(EVALUATION.learning_rates)["rescaled"]
    assert SPEC_SIZE.learning_rate("xavier") == dict(EVALUATION.learning_rates)["xavier"]
    assert SPEC_SIZE.learning_rate("mixed:0.25") == dict(NOISE_EVALUATION.learning_rates)["mixed:0.25"]
    assert SPEC_SIZE.experiment in REPAIR_EXPERIMENTS
    from rasping.config import TrainConfig

    # the evaluation's own N gets the evaluation's settings; every N the same steps (to rounding)
    assert SPEC_SIZE.epochs_and_patience(SPEC_SIZE.reused_size) == (TrainConfig.n_epochs,
                                                                    TrainConfig.early_stopping_patience)
    assert SPEC_SIZE.epochs_and_patience(100) == (10_000 * 157, 500 * 157)
    for n in SPEC_SIZE.sizes:
        e, p = SPEC_SIZE.epochs_and_patience(n)
        spe = -(-n // TrainConfig.batch_size)
        assert 0 <= e * spe - 10_000 * 157 < spe and 0 <= p * spe - 500 * 157 < spe


def test_launcher_covers_every_run_once_and_mixes_each_stretch(monkeypatch, tmp_path):
    launch = load("experiments/spec_size_starts/launch.py")
    monkeypatch.setattr(launch, "RUNS_DIR", tmp_path)
    cmds, n, n_mutants = launch.commands()
    ids = {m.job_id for m in tuning.evaluation_mutants("raspbugs")}
    combos = {(s, n_) for s in SPEC_SIZE.starts for n_ in SPEC_SIZE.sizes}
    assert n_mutants == len(ids) == 805 and n == len(cmds) == len(ids) * len(combos)
    runs = Counter((arg(c, "--job-id"), arg(c, "--init"), int(arg(c, "--n-train"))) for c in cmds)
    assert set(runs.values()) == {1} and {j for j, _, _ in runs} == ids
    assert {(s, n_) for _, s, n_ in runs} == combos
    for c in cmds:
        s, n_ = arg(c, "--init"), int(arg(c, "--n-train"))
        assert int(arg(c, "--n-val")) == n_ // 8
        assert (int(arg(c, "--n-epochs")), int(arg(c, "--patience"))) == SPEC_SIZE.epochs_and_patience(n_)
        assert arg(c, "--learning-rate") == f"{SPEC_SIZE.learning_rate(s):g}"
        assert arg(c, "--seed") == str(SPEC_SIZE.seed) and arg(c, "--selection") == EVALUATION.selection
        assert arg(c, "--logit-scale") == f"{EVALUATION.logit_scale:g}"
        assert arg(c, "--adam-eps") == f"{EVALUATION.adam_eps:g}"
        assert arg(c, "--out").startswith(str(tmp_path / SPEC_SIZE.experiment) + "/")
        assert arg(c, "--out").endswith(f"_n{n_}_seed_{SPEC_SIZE.seed}")
    # every packed queue (16 commands at --pack 8) holds the largest size, so its GPU stays busy
    for i in range(0, len(cmds) - 16, 16):
        assert max(int(arg(c, "--n-train")) for c in cmds[i:i + 16]) == max(SPEC_SIZE.sizes)
    # a finished run is skipped
    c = cmds[0]
    (tmp_path.joinpath(arg(c, "--out").removeprefix(str(tmp_path) + "/")) / "run.json").parent.mkdir(parents=True)
    (tmp_path.joinpath(arg(c, "--out").removeprefix(str(tmp_path) + "/")) / "run.json").write_text("{}")
    assert len(launch.commands()[0]) == len(cmds) - 1


def test_bfs_launcher_evaluation_mutants(monkeypatch, tmp_path):
    from click.testing import CliRunner

    launch = load("experiments/symbolic_baselines/launch.py")
    sent = {}
    monkeypatch.setattr(launch.cluster, "submit_from_cli", lambda cmds, name, *a, **kw: sent.update(cmds=cmds, name=name))
    monkeypatch.setattr(launch, "run_dir", lambda *a, **kw: tmp_path)
    r = CliRunner().invoke(launch.main, ["--method", "bfs", "--benchmark", "interpbench", "--evaluation", "--dry-run"])
    assert r.exit_code == 0, r.output
    ids = {m.job_id for m in tuning.evaluation_mutants("interpbench")}
    assert {arg(c, "--job-id") for c in sent["cmds"]} == ids
    assert all(arg(c, "--budget") == str(EVALUATION.bfs_budget) for c in sent["cmds"])
    r = CliRunner().invoke(launch.main, ["--method", "bfs", "--evaluation", "--n-per-program", "3", "--dry-run"])
    assert r.exit_code != 0


def test_bfs_runs_checks():
    import pandas as pd
    import pytest

    analyze = load("experiments/evaluation/analyze.py")
    ids = [m.job_id for m in tuning.evaluation_mutants("interpbench")]
    df = pd.DataFrame({"job_id": ids, "budget": EVALUATION.bfs_budget, "num_killed": 0, "test_acc": 1.0,
                       "mem_limit_gb": 32.0})
    d = analyze.bfs_runs(df, "interpbench")
    assert len(d) == len(ids) and set(d["arm"]) == {"BFS"} and set(d["seed"]) == {0}
    with pytest.raises(ValueError, match="killed"):
        analyze.bfs_runs(df.assign(num_killed=[1] + [0] * (len(ids) - 1)), "interpbench")
    assert len(analyze.bfs_runs(df.assign(num_killed=1, mem_limit_gb=128.0), "interpbench")) == len(ids)
    with pytest.raises(ValueError, match="several"):
        analyze.bfs_runs(pd.concat([df, df.iloc[:1]]), "interpbench")
    with pytest.raises(ValueError):
        analyze.bfs_runs(df.iloc[1:], "interpbench")  # incomplete


def test_bfs_launcher_refuses_and_reruns_killed(monkeypatch, tmp_path):
    import json

    from click.testing import CliRunner

    launch = load("experiments/symbolic_baselines/launch.py")
    sent = {}
    monkeypatch.setattr(launch.cluster, "submit_from_cli", lambda cmds, name, *a, **kw: sent.update(cmds=cmds))
    monkeypatch.setattr(launch, "run_dir", lambda *a, **kw: tmp_path)
    base = ["--benchmark", "interpbench", "--evaluation", "--dry-run"]
    assert CliRunner().invoke(launch.main, ["--method", "gp", *base]).exit_code != 0
    assert CliRunner().invoke(launch.main, ["--method", "bfs", "--budget", "1000", *base]).exit_code != 0
    assert CliRunner().invoke(launch.main, ["--method", "bfs", "--rerun-killed", *base]).exit_code != 0  # 32 GB
    ids = sorted(m.job_id for m in tuning.evaluation_mutants("interpbench"))
    for j, killed, mem in ((ids[0], 1, None), (ids[1], 2, 128.0), (ids[2], 0, None)):
        (tmp_path / f"{j}.json").write_text(json.dumps({"job_id": j, "num_killed": killed, "mem_limit_gb": mem}))
    r = CliRunner().invoke(launch.main, ["--method", "bfs", "--benchmark", "interpbench", "--evaluation",
                                         "--rerun-killed", "--mem-gb", "128"])
    assert r.exit_code == 0, r.output
    assert [arg(c, "--job-id") for c in sent["cmds"]] == [ids[0]]  # only the killed-below-limit record
    assert (tmp_path / "killed" / f"{ids[0]}.json").exists() and (tmp_path / f"{ids[1]}.json").exists()
