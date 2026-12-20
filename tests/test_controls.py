"""M3/M4 controls (F51): reference pseudo-mutants, the loss's logit scale, Adam's epsilon, and
deterministic compiled layouts (F50)."""

import importlib.util

import jax
import numpy as np
import pytest

from rasping import data, programs
from rasping.benchmarks import RASPBUGS, get_mutant, reference_mutant
from rasping.config import CONTROLS, REPO_ROOT
from rasping.losses import cross_entropy_loss, scaled_cross_entropy_loss
from rasping.model import compile_program


def _flat(model):
    return np.concatenate([np.ravel(v) for layer in sorted(model.params)
                           for _, v in sorted(model.params[layer].items())])


def test_reference_mutant_is_the_correct_program():
    m = get_mutant("reference:reverse")
    assert m == reference_mutant("reverse") and m.mutation_order == 0 and m.diff == ""
    assert m.source == programs.reference_source("reverse") and m.benchmark == "raspbugs"
    model = m.compile()
    assert np.array_equal(_flat(model), _flat(compile_program("reverse")))
    assert model.exact_match(data.load("reverse", "test")[:200]).all()


def test_compiled_layout_does_not_depend_on_earlier_compiles():
    """F50: the same mutant compiled repeatedly in one process gets the same parameters (the
    audit's example: its third compile used to differ, once a label id gained a digit)."""
    import itertools

    from tracr.rasp import rasp

    m = next(x for x in RASPBUGS.mutants() if x.job_id.startswith("9f9f689f"))
    first = _flat(m.compile())
    assert all(np.array_equal(first, _flat(m.compile())) for _ in range(5))
    # The fix itself: label ids start at 10**9, so they keep one digit count whatever ran
    # before (this fails without it however the test is ordered).
    assert next(rasp.RASPExpr._ids) >= 10**9
    saved = rasp.RASPExpr._ids
    try:  # jump far along the counter, still in the fix's 10-digit range: same layout
        rasp.RASPExpr._ids = itertools.count(next(saved) + 7 * 10**8)
        assert np.array_equal(first, _flat(m.compile()))
    finally:
        rasp.RASPExpr._ids = saved


def test_logit_scale():
    assert scaled_cross_entropy_loss(1.0) is cross_entropy_loss
    model = compile_program("reverse")
    X, Y = data.encode(data.load("reverse", "test")[:64], model)
    loss = lambda T, p: float(scaled_cross_entropy_loss(T).apply(p, X, Y, model.pad_token, model._forward))
    assert loss(30.0, model.params) < 1e-6 < loss(1.0, model.params)  # the correct program
    model.set_random_weights("xavier")
    logits = 30.0 * model.forward(X).unembedded_output
    logp = jax.nn.log_softmax(logits)
    mask = np.array(X != model.pad_token)
    mask[:, 0] = False
    ce = -np.take_along_axis(np.asarray(logp), np.asarray(Y)[..., None], -1)[..., 0]
    expected = np.mean((ce * mask).sum(1) / mask.sum(1))
    assert loss(30.0, model.params) == pytest.approx(expected, rel=1e-9)


def test_launcher_design():
    spec = importlib.util.spec_from_file_location("controls_launch", REPO_ROOT / "experiments/controls/launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.programs_with_mutants()) == 79  # RaspBugs 4, TracrBench 58, InterpBench 17
    cal = mod.runs("calibration")
    n = len(CONTROLS.logit_scales) * len(CONTROLS.adam_eps) * len(CONTROLS.calibration_seeds)
    assert len(cal) == n == 48 and len({name for name, _ in cal}) == n
    assert all(args[args.index("--patience") + 1] == "0" for _, args in cal)  # fixed epochs
    assert len(mod.runs("reference_xavier")) == 3
