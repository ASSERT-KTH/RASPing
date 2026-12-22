"""InterpBench programs (registry, specifications, inclusion rules)."""

import importlib.util
import json

import pytest
from tracr.rasp import rasp

from rasping import data, programs
from rasping.config import DATA_DIR, INTERPBENCH, INTERPBENCH_DIR, PROGRAMS

RECORDS = programs.interpbench_records()
INCLUDED = [r for r in RECORDS if r["included"]]


def _import_programs():
    spec = importlib.util.spec_from_file_location("import_programs", INTERPBENCH_DIR / "import_programs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_records_follow_the_rules():
    assert [r["case"] for r in RECORDS] == list(INTERPBENCH.cases) and len(RECORDS) == 37
    for r in INCLUDED:
        assert r["reason"] is None and r["test_accuracy"] == 1.0 and not r["numerical_output"]
        assert max(r["const_baseline"], r["identity_baseline"]) < INTERPBENCH.max_trivial_accuracy
    excluded = {r["case"]: r["reason"].split(":")[0] for r in RECORDS if not r["included"]}
    assert excluded == {3: "numerical output", 4: "numerical output", 39: "numerical output",
                        5: "trivial", 8: "trivial", 24: "trivial",
                        # F47: trivial once None targets are not scored, as exact match scores them
                        10: "trivial", 12: "trivial", 19: "trivial", 21: "trivial", 23: "trivial",
                        32: "trivial",
                        7: "duplicate of raspbugs hist (same functions up to names)"}


def test_registry_and_files():
    ps = programs.interpbench_programs()
    assert [p.name for p in ps] == sorted(r["name"] for r in INCLUDED) and len(ps) == 24
    assert not {p.name for p in ps} & (set(PROGRAMS) | {p.name for p in programs.tracrbench_programs()})
    for p, r in zip(ps, sorted(INCLUDED, key=lambda r: r["name"])):
        assert p.benchmark == "interpbench" and p.mlp_exactness == INTERPBENCH.mlp_exactness == 100
        assert (list(p.vocab), p.max_len, p.causal) == (r["vocab"], r["max_len"], r["causal"])
        src = p.source_path.read_text()
        assert src.startswith("from tracr.rasp import rasp\n") and src.endswith("\n")  # diffs apply
        assert "def make_program():" in src and "circuits_benchmark" not in src
        assert all((DATA_DIR / p.data_file(s)).exists() for s in ("train", "val", "test"))
    assert programs.get("case_02").source_path == INTERPBENCH_DIR / "source" / "case_02.py"


@pytest.mark.parametrize("name", [r["name"] for r in INCLUDED])
def test_specification_is_the_programs_output(name):
    p, r = programs.get(name), next(r for r in INCLUDED if r["name"] == name)
    sop = programs.build_sop(p.source_path.read_text(), name)
    splits = [data.load(name, s) for s in ("train", "val", "test")]
    assert sum(map(len, splits)) == r["n_examples"]
    assert len({tuple(x) for s in splits for x, _ in s}) == r["n_examples"]  # distinct inputs
    for x, y in splits[2][:100]:
        assert x[0] == y[0] == "BOS" and len(x) == len(y)
        assert r["min_len"] <= len(x) - 1 <= r["max_len"] and set(x[1:]) <= set(p.vocab)
        assert y[1:] == list(rasp.evaluate(sop, x[1:]))
    # F46: every example has a scored (non-None) target
    assert all(any(t is not None for t in y[1:]) for s in splits for _, y in s)
    # F47: rule 3 recomputed as exact match scores it (None targets not scored)
    test = splits[2]

    def rate(pred):
        return sum(all(q == t for q, t in zip(pred(x[1:]), y[1:]) if t is not None)
                   for x, y in test) / len(test)

    values = {t for _, y in test for t in y[1:]} - {None}
    assert rate(lambda x: x) == r["identity_baseline"] < INTERPBENCH.max_trivial_accuracy
    assert max(rate(lambda x, c=c: [c] * len(x)) for c in values) == r["const_baseline"]
    assert r["const_baseline"] < INTERPBENCH.max_trivial_accuracy


def test_rows_without_scored_positions():
    """F46: a row whose targets are all None adds 0 to the loss instead of making it NaN, and
    rule 3 scores exact match the way the model does (None targets not scored, F47)."""
    from rasping.losses import cross_entropy_loss
    from rasping.model import compile_program

    model = compile_program("reverse")
    inp = ["BOS", "a", "b", "c"]
    some = [(inp, ["BOS", None, "b", None])]
    X1, Y1 = data.encode(some, model)
    X2, Y2 = data.encode(some + [(inp, ["BOS", None, None, None])], model)
    model.set_random_weights("xavier")
    one, two = (float(cross_entropy_loss.apply(model.params, X, Y, model.pad_token, model._forward))
                for X, Y in ((X1, Y1), (X2, Y2)))
    assert one > 0 and two == pytest.approx(one / 2, rel=1e-9)
    m = _import_programs().matches
    assert m(["a", "b"], [None, "b"]) and m(["x"], [None]) and not m(["a", "b"], ["b", "b"])


def test_smallest_programs_compile_exactly():
    from rasping.model import compile_program

    for r in sorted(INCLUDED, key=lambda r: r["n_params"])[:3]:
        model = compile_program(r["name"])
        assert model.n_params == r["n_params"]
        assert float(model.exact_match(data.load(r["name"], "test")).mean()) == 1.0


def test_inlined_source_and_duplicates():
    mod = _import_programs()
    case_src = '''
from tracr.rasp import rasp
from circuits_benchmark.benchmark.common_programs import make_length, shift_by
import random


class Case99:
    def get_program(self):
        return make_thing(rasp.tokens)


def make_thing(sop):
    return shift_by(1, sop)


def unused():
    return random.random()
'''
    helpers = '''
from tracr.rasp import rasp


@causal_and_regular
def shift_by(offset, sop):
    return rasp.Aggregate(rasp.Select(rasp.indices, rasp.indices, lambda k, q: q == k + offset), sop)


def make_length():
    return rasp.SelectorWidth(rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.TRUE))
'''
    src = mod.program_source(case_src, helpers, 99)
    assert src.startswith("from tracr.rasp import rasp\n\n\ndef shift_by(")  # no decorator, no `random`
    assert "make_length" not in src and "unused" not in src and src.endswith("return make_thing(rasp.tokens)\n")
    assert mod.thin_wrapper(src) and "make_program" not in mod.without_wrapper(src)
    assert programs.module_from_source(src).make_program().label  # it builds


def test_programs_json_is_stable():
    text = programs.INTERPBENCH_PROGRAMS.read_text()
    assert json.loads(text) == list(RECORDS)


def test_mutant_manifest():
    from collections import Counter

    from rasping.benchmarks import INTERPBENCH as BENCH
    ms = BENCH.mutants()  # distinct mutants, deduped before the per-program pick (F59)
    counts = Counter(m.program for m in ms)
    assert len(ms) == 326 and len(counts) == 17
    assert {p: n for p, n in counts.items() if n != INTERPBENCH.mutants_per_program} == {"case_15": 6}
    # every buggy mutant of these changes the output vocabulary (not representable, F6)
    none = {"case_26", "case_28", "case_29", "case_34", "case_35", "case_36", "case_37"}
    assert set(counts) == {p.name for p in programs.interpbench_programs()} - none
    assert Counter(m.mutation_order for m in ms) == {1: 69, 2: 60, 3: 79, 4: 62, 5: 56}
