"""Mutation oracle for InterpBench programs: decides whether a mutated program is buggy.

As TracrBench's oracle (tracrbench/oracle/test_program.py), with each program's own compile
settings (vocabulary, maximum length, `mlp_exactness`, causal attention, `programs.get(name)`).
Positions whose target is None (e.g. past the end of a shift) are not scored (`Model.exact_match`). Printed markers, parsed by
raspbugs/build_manifest.py:
    "UNCOMPILABLE MODEL"   Tracr cannot compile the mutant
    "REPRESENTABLE: <b>"   whether the compiled output vocabulary contains every target token
    "Accuracy: <x>"        exact-match accuracy of the compiled mutant on the whole test split
    "MODEL IS NOT BUGGY"   the mutant is correct on every test example (the test passes)
"""

from pathlib import Path

import pytest

from rasping import data, programs
from rasping.model import Model

SOURCE = Path(__file__).resolve().parents[1] / "source"
NAMES = [p.name for p in programs.interpbench_programs()]


@pytest.fixture(params=NAMES, ids=NAMES)
def name(request):
    return request.param


@pytest.fixture
def sop(name):
    return programs.build_sop((SOURCE / f"{name}.py").read_text(), name)


def test_model(name, sop):
    p = programs.get(name)
    try:
        model = Model(sop, p.vocab, p.max_len, name, mlp_exactness=p.mlp_exactness, causal=p.causal)
    except Exception as e:
        # Survive if the model is not compilable (we want to kill the buggy ones)
        print(str(e))
        print("UNCOMPILABLE MODEL")
        return
    print("REPRESENTABLE: ", not data.unrepresentable_outputs(name, model))
    accuracy = float(model.exact_match(data.load(name, "test")).mean())
    print("Accuracy: ", accuracy)
    assert accuracy == 1.0
    print("MODEL IS NOT BUGGY")
