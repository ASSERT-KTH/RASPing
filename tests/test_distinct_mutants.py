"""Distinct mutants (F59): within a program, mutants with the same source are one mutant, and
the generation pipeline dedupes before it selects a benchmark."""

import gzip
import importlib.util
import json

import pytest

from rasping.benchmarks import BENCHMARKS, RASPBUGS, TRACRBENCH, Benchmark
from rasping.config import REPO_ROOT

#: (benchmark mutants, manifest records before F59)
SIZES = {"raspbugs": (805, 847), "tracrbench": (1142, 1153), "interpbench": (326, 328)}


def _build_manifest():
    spec = importlib.util.spec_from_file_location("build_manifest", REPO_ROOT / "raspbugs" / "build_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", sorted(SIZES))
def test_benchmarks_hold_distinct_mutants(name):
    b = BENCHMARKS[name]
    now, before = b.mutants(), b.mutants(history=True)
    if not now:
        pytest.skip(f"no {name} manifest")
    assert (len(now), len(before)) == SIZES[name]
    assert len({(m.program, m.source) for m in now}) == len(now)  # no two share program and source
    for m in before:
        if b.in_benchmark(m.job_id):
            assert b.duplicate_of(m.job_id) is None
        elif b.duplicate_of(m.job_id) is not None:
            k = b.get(b.duplicate_of(m.job_id))
            assert b.in_benchmark(k.job_id) and (k.program, k.source) == (m.program, m.source)
            assert (k.mutation_order, k.job_id) < (m.mutation_order, m.job_id)  # the kept one
        assert b.get(m.job_id).job_id == m.job_id and m.job_id in b  # old ids still resolve
    with pytest.raises(KeyError):
        b.duplicate_of("not-a-job-id")


def test_raspbugs_is_its_old_manifest_without_duplicates():
    """RaspBugs keeps every representable buggy mutant, so deduping before selection is the old
    manifest minus the records that repeat a program and source (42)."""
    bm = _build_manifest()
    rows = [{"job_id": m.job_id, "program": m.program, "mutation_order": m.mutation_order,
             "source": m.source, "representable": True} for m in RASPBUGS.mutants(history=True, sort=False)]
    bm.select(rows, "raspbugs")
    assert [r["job_id"] for r in rows if r["selected"]] == [m.job_id for m in RASPBUGS.mutants(sort=False)]


def test_build_manifest_dedupes_before_selecting():
    """Same source in one program: one candidate (lowest order, then smallest job_id); in two
    programs: two (different specifications). Non-representable rows are never candidates."""
    bm = _build_manifest()
    rows = [{"job_id": j, "program": p, "mutation_order": o, "source": s, "representable": rep}
            for j, p, o, s, rep in [("b", "sort", 2, "S", True), ("a", "sort", 3, "S", True),
                                    ("c", "sort", 2, "S", True), ("0", "sort", 1, "S", False),
                                    ("d", "hist", 1, "S", True), ("e", "hist", 1, "T", True)]]
    bm.select(rows, "raspbugs")
    assert {r["job_id"]: r["duplicate_of"] for r in rows} == {"b": None, "a": "b", "c": "b", "0": None,
                                                              "d": None, "e": None}
    assert [r["job_id"] for r in rows if r["selected"]] == ["b", "d", "e"]


@pytest.mark.parametrize("name", ["tracrbench", "interpbench"])
def test_labels_table_matches_the_manifest(name):
    import pandas as pd

    b = BENCHMARKS[name]
    t = pd.read_csv(b.manifest.parent / "mutants.csv.gz")
    assert set(t.loc[t["selected"], "job_id"]) == {m.job_id for m in b.mutants()}
    assert t.loc[t["selected"], "duplicate_of"].isna().all()
    assert (t["duplicate_of"].notna() <= t["representable"]).all()


def test_history_benchmark_loads_and_samples(tmp_path):
    """A benchmark without a pre-F59 manifest has no history; old samples reproduce with
    history=True (the init pilot's recorded selection)."""
    with gzip.open(tmp_path / "toy.jsonl.gz", "wt") as f:
        f.write(json.dumps({"job_id": "x", "program": "sort", "mutation_order": 1, "operators": [],
                            "source": "S", "diff": ""}) + "\n")
    toy = Benchmark("toy", tmp_path)
    assert [m.job_id for m in toy.mutants()] == ["x"] and toy.mutants(history=True) == []
    for p in RASPBUGS.programs():
        assert all(RASPBUGS.in_benchmark(j) for j in RASPBUGS.stratified_sample(p, 20, 0))
    sel = REPO_ROOT / "results" / "v2" / "init_pilot" / "selected_jobs.json"
    if sel.exists():  # the init pilot's recorded sample (raw results are not in git)
        rec = json.loads(sel.read_text())
        drawn = {p: RASPBUGS.stratified_sample(p, rec["n_per_program"], rec["sample_seed"], history=True)
                 for p in rec["selection"]}
        assert drawn == rec["selection"]
        import importlib.util as iu

        spec = iu.spec_from_file_location("init_pilot_launch", REPO_ROOT / "experiments" / "init_pilot" / "launch.py")
        mod = iu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        twins = {j: mod.pick_twin(j, rec["sample_seed"]) for js in rec["selection"].values() for j in js}
        assert twins == rec["twins"]


def test_tracrbench_programs_unchanged():
    assert TRACRBENCH.programs() == sorted({m.program for m in TRACRBENCH.mutants(history=True)})


def test_tracrbench_select_dedupes_before_the_pick():
    """60 representable rows of one program with 30 sources: 20 distinct mutants are drawn
    from the 30 kept candidates, as stratified_ids over them gives (F59)."""
    from rasping.benchmarks import stratified_ids
    from rasping.config import TRACRBENCH as RULES

    bm = _build_manifest()
    rows = [{"job_id": f"m{i:03d}", "program": "sorting", "mutation_order": 1 + i % 5,
             "source": f"S{i % 30}", "representable": True} for i in range(60)]
    bm.select(rows, "tracrbench")
    sel = [r for r in rows if r["selected"]]
    assert len(sel) == 20 and len({r["source"] for r in sel}) == 20
    assert all(r["duplicate_of"] is None for r in sel)
    cands = [(r["job_id"], r["mutation_order"]) for r in rows if r["duplicate_of"] is None]
    assert len(cands) == 30
    assert {r["job_id"] for r in sel} == set(stratified_ids(cands, RULES.mutants_per_program, RULES.sample_seed))
