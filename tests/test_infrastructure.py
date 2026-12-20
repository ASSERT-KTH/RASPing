"""Shared infrastructure: unscored (None) targets, causal compilation, batched evaluation of
large models (F44), failed mutations (F41) and sampled mutation orders (F45)."""

import importlib.util

import pytest
from tracr.rasp import rasp

from rasping import data
from rasping.config import RASPBUGS_DIR
from rasping.model import Model, compile_program


def test_exact_match_skips_unscored_targets():
    """None targets (data.UNSCORED) are not scored by exact match."""
    model = compile_program("reverse")
    inp = ["BOS", "a", "b", "c"]
    out = model.predict([inp])[0]
    assert out[1:] == ["c", "b", "a"]
    assert model.exact_match([(inp, ["BOS", None, "b", None])]).tolist() == [True]
    assert model.exact_match([(inp, ["BOS", None, "a", None])]).tolist() == [False]
    assert model.exact_match([(inp, ["BOS", "c", "b", "a"])]).tolist() == [True]
    assert not data.unrepresentable_outputs("reverse", model)


def test_causal_compilation():
    """A causal model sees only each position's prefix: the running count of "a"s."""
    count_a = rasp.SelectorWidth(rasp.Select(rasp.tokens, rasp.tokens,
                                             lambda k, q: k == "a")).named("count_a")
    inp = ["BOS", "a", "b", "a", "a"]
    full = Model(count_a, {"a", "b"}, 5, "count_a")
    causal = Model(count_a, {"a", "b"}, 5, "count_a", causal=True)
    assert causal.causal and not full.causal
    assert full.predict([inp])[0][1:] == [3, 3, 3, 3]
    assert causal.predict([inp])[0][1:] == [1, 1, 2, 3]


def test_unscored_targets_are_masked_in_training():
    """None targets encode as UNSCORED and count in neither the loss nor the accuracy."""
    import jax
    import jax.numpy as jnp

    from rasping.losses import cross_entropy_loss

    model = compile_program("reverse")
    inp = ["BOS", "a", "b", "c"]
    right = [(inp, ["BOS", None, "b", None])]
    wrong = [(inp, ["BOS", None, "a", None])]
    X, Y = data.encode(right, model)
    assert Y[0, 0] != data.UNSCORED and Y[0, 1] == Y[0, 3] == data.UNSCORED and Y[0, 2] >= 0
    assert (Y[0, 4:] >= 0).all()  # padding keeps a real token, masked by the input
    assert float(model.accuracy(X, Y)) == 1.0
    Xw, Yw = data.encode(wrong, model)
    assert float(model.accuracy(Xw, Yw)) == 0.0
    for d in (right, wrong):
        assert float(model.accuracy(*data.encode(d, model))) == model.exact_match(d).mean()

    model.set_random_weights("xavier")  # a non-degenerate loss
    loss = float(cross_entropy_loss.apply(model.params, X, Y, model.pad_token, model._forward))
    logp = jax.nn.log_softmax(model.forward(X).unembedded_output)
    assert loss == pytest.approx(-float(logp[0, 2, Y[0, 2]]), rel=1e-6)  # position 2 only
    full = data.encode([(inp, ["BOS", "c", "b", "a"])], model)
    assert jnp.array_equal(full[0], X) and not jnp.array_equal(full[1], Y)


def test_program_build_errors_are_failed_mutations():
    """F41: an error while building the mutated program labels the mutant FAILED_MUTATION."""
    spec = importlib.util.spec_from_file_location("build_manifest", RASPBUGS_DIR / "build_manifest.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    out = ("oracle/test_program.py E\n___ ERROR at setup of test_model[case_09] ___\n"
           "E   ValueError: slice step cannot be zero\n")
    assert bm.label({"output": out}) == {"status": "FAILED_MUTATION"}
    with pytest.raises(ValueError, match="Unknown oracle output"):
        bm.label({"output": "something else"})


def test_large_models_are_evaluated_in_batches():
    """Evaluating in batches (models above LARGE_MODEL_PARAMS) gives the whole-split results;
    smaller models still evaluate a whole split at once."""
    from rasping.config import LARGE_MODEL_PARAMS
    from rasping.losses import cross_entropy_loss
    from rasping.repair import _agreement
    from rasping.train import Trainer

    model = compile_program("reverse")
    assert model.n_params <= LARGE_MODEL_PARAMS and model.eval_batch is None
    X, Y = data.encode(data.load("reverse", "test")[:50], model)
    other = compile_program("reverse")
    other.set_random_weights("xavier")
    whole = (float(model.accuracy(X, Y)), float(other.accuracy(X, Y)), _agreement(other, model, X, Y),
             float(Trainer(other, X, Y, cross_entropy_loss, X_val=X, Y_val=Y)._val_loss(other.params)))
    for m in (model, other):
        m.eval_batch = 7  # 50 = 7 * 7 + 1: uneven batches
    batched = (model.accuracy(X, Y), other.accuracy(X, Y), _agreement(other, model, X, Y),
               float(Trainer(other, X, Y, cross_entropy_loss, X_val=X, Y_val=Y)._val_loss(other.params)))
    assert whole[0] == 1.0 and whole[0] == batched[0] and whole[1] == batched[1]
    assert whole[2] == batched[2] < 1.0
    assert batched[3] == pytest.approx(whole[3], rel=1e-12)


def test_rejection_sampling_matches_the_forks_distribution():
    """raspbugs/sample_init.py (F45) samples the fork's set: combinations at distinct locations,
    uniformly, without replacement."""
    import itertools
    import random
    import sys
    from collections import Counter

    sys.path.insert(0, str(RASPBUGS_DIR))
    from sample_init import sample_combinations

    locations = ["a", "a", "b", "c", "c", "d"]
    valid = [c for c in itertools.combinations(range(6), 3) if len({locations[i] for i in c}) == 3]
    rng = random.Random(0)
    assert sorted(sample_combinations(locations, 3, len(valid), rng)) == valid  # all, no repeats
    counts = Counter(c for _ in range(2000) for c in sample_combinations(locations, 3, 1, rng))
    assert set(counts) == set(valid)
    expected = 2000 / len(valid)
    assert all(abs(n - expected) < 5 * expected ** 0.5 for n in counts.values())
