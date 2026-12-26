"""Starting points for repair (`rasping.repair.INITS`) and the model methods behind them."""

import jax
import numpy as np
import pytest

from rasping import raspbugs
from rasping.config import DETERMINISTIC_XLA_FLAG
from rasping.model import MLP_EXACTNESS, SOFTMAX_COLDNESS
from rasping.repair import check_init, repair

JOB = "2a722d5d5449441fad93f98c73c633a2"  # hist, order 1


def leaves(params):
    return {f"{k}/{s}": np.asarray(params[k][s]) for k in params for s in params[k]}


@pytest.fixture(scope="module")
def compiled():
    return raspbugs.get(JOB).compile()


def test_default_sharpness_is_exact(compiled):
    soft = raspbugs.get(JOB).compile(softmax_coldness=SOFTMAX_COLDNESS, mlp_exactness=MLP_EXACTNESS)
    a, b = leaves(compiled.params), leaves(soft.params)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_softer_compilation_keeps_shapes_and_shrinks_weights(compiled):
    soft = raspbugs.get(JOB).compile(softmax_coldness=30, mlp_exactness=36)
    a, b = leaves(compiled.params), leaves(soft.params)
    assert {k: v.shape for k, v in a.items()} == {k: v.shape for k, v in b.items()}
    assert max(np.abs(v).max() for v in b.values()) < max(np.abs(v).max() for v in a.values())


def test_shuffled_permutes_within_tensors():
    m = raspbugs.get(JOB).compile()
    before = leaves(m.params)
    m.set_prng_key(0)
    m.set_shuffled_weights()
    after = leaves(m.params)
    for k in before:
        assert np.array_equal(np.sort(before[k], axis=None), np.sort(after[k], axis=None)), k
    assert any(not np.array_equal(before[k], after[k]) for k in before)


def test_rescaled_keeps_structure_at_xavier_scale():
    m = raspbugs.get(JOB).compile()
    before = leaves(m.params)
    m.set_rescaled_weights()
    for k, v in leaves(m.params).items():
        if v.ndim < 2:
            assert not v.any(), k  # biases zeroed, as in "xavier"
        elif before[k].std() > 0:
            fan_in, fan_out = int(np.prod(v.shape[:-1])), v.shape[-1]
            assert np.isclose(v.std(), np.sqrt(2 / (fan_in + fan_out))), k
            assert np.array_equal(np.sign(v), np.sign(before[k])), k  # same structure


def test_mixed_interpolates_rescaled_and_xavier():
    """mixed:<a> = sqrt(1-a) * rescaled + sqrt(a) * Xavier draw (F63): a=0 is rescaled exactly,
    biases are zero, and the scale stays at Xavier's for any a."""
    ref = raspbugs.get(JOB).compile()
    ref.set_rescaled_weights()
    rescaled = leaves(ref.params)
    zero = raspbugs.get(JOB).compile()
    zero.set_prng_key(0)
    zero.set_mixed_weights(0.0)
    assert all(np.array_equal(v, rescaled[k]) for k, v in leaves(zero.params).items())
    for a in (0.25, 0.5, 1.0):
        m = raspbugs.get(JOB).compile()
        m.set_prng_key(1)
        m.set_mixed_weights(a)
        for k, v in leaves(m.params).items():
            if v.ndim < 2:
                assert not v.any(), k
            elif v.size >= 400:  # enough entries for the scale to show
                fan_in, fan_out = int(np.prod(v.shape[:-1])), v.shape[-1]
                xs = np.sqrt(2 / (fan_in + fan_out))
                expect = xs * np.sqrt(a if rescaled[k].std() == 0 else 1.0)  # zero tensors: noise part only
                assert 0.7 * expect < v.std() < 1.3 * expect, (k, a, v.std(), expect)
        if a < 1:  # the structure survives: correlated with rescaled
            big = [k for k, v in rescaled.items() if v.ndim >= 2 and v.std() > 0 and v.size >= 400]
            assert all(np.corrcoef(leaves(m.params)[k].ravel(), rescaled[k].ravel())[0, 1] > 0.3 for k in big)
    with pytest.raises(ValueError):
        raspbugs.get(JOB).compile().set_mixed_weights(1.5)


@pytest.mark.parametrize("ok", ["compiled", "xavier", "shuffled", "rescaled", "soft:30", "soft:2.5",
                                "from:" + "a" * 32, "mixed:0", "mixed:0.25", "mixed:1", "mixed:1.0"])
def test_check_init_accepts(ok):
    assert check_init(ok) == ok


@pytest.mark.parametrize("bad", ["bogus", "soft:", "soft:x", "soft:0", "from:123", "xavier:1",
                                 "mixed:", "mixed:1.5", "mixed:-0.1", "mixed:x", "mixed"])
def test_check_init_rejects(bad):
    with pytest.raises(ValueError):
        check_init(bad)


def test_from_rejects_itself():
    with pytest.raises(ValueError, match="another mutant"):
        repair(JOB, init=f"from:{JOB}", n_train=64, progress=False)


def test_from_rejects_different_shapes():
    t = raspbugs.architectures()
    sig = t.loc[t.job_id == JOB, "signature"].item()
    other = t[(t.program == "hist") & (t.signature != sig)].job_id.iloc[0]
    with pytest.raises(AssertionError, match="mismatch"):
        repair(JOB, init=f"from:{other}", n_train=64, progress=False)


def test_repair_records_start_metrics():
    from dataclasses import replace

    from rasping.config import TrainConfig

    cfg = replace(TrainConfig(), n_epochs=1)
    rec = repair(JOB, config=cfg, init="soft:100", n_train=64, n_val=32, progress=False)
    assert rec.start_agreement == 1.0
    assert rec.start_test_accuracy == rec.initial_test_accuracy
    rec = repair(JOB, config=cfg, init="xavier", n_train=64, n_val=32, progress=False)
    assert rec.start_agreement < 0.5
    assert rec.device == "cpu:0"  # provenance: the JAX device the run trained on
    assert DETERMINISTIC_XLA_FLAG in rec.xla_flags.split()  # set by rasping._jax_setup (F39)
