"""Correctness losses (Haiku-transformed so they can call the compiled forward pass)."""

from rasping import _jax_setup  # noqa: F401

import haiku as hk
import jax
import jax.numpy as jnp


@hk.without_apply_rng
@hk.transform
def cross_entropy_loss(x, y, padToken, forward):
    """Mean over sequences of the token-level cross-entropy, BOS, padding and unscored
    targets (`data.UNSCORED`, negative) masked."""
    logits = forward(x).unembedded_output
    mask = jnp.ones_like(y).at[:, 0].set(0)
    pad_mask = jnp.where((x != padToken) & (y >= 0), mask, 0)
    log_probs = jax.nn.log_softmax(logits)
    one_hot = jax.nn.one_hot(y, logits.shape[-1])
    ce = -jnp.sum(one_hot * log_probs, axis=-1)
    # A row with no scored position (all targets unscored) would divide by zero and make the
    # whole batch NaN (F46); it contributes 0 instead. Exact for every other row.
    ce = jnp.sum(ce * pad_mask, axis=-1) / jnp.maximum(jnp.sum(pad_mask, axis=-1), 1)
    return jnp.mean(ce)


def scaled_cross_entropy_loss(logit_scale: float):
    """`cross_entropy_loss` on `logit_scale` times the logits (M3 control, F51).

    Tracr's readout is a fixed projection: a correct compiled program has logits of about 1
    for the right token and 0 for the others, so its cross-entropy is about 1 and training
    reshapes the circuit to sharpen it. Scaling the logits by T makes the correct program's
    loss near 0 for large T. Accuracy (an argmax) is unchanged. T = 1 is `cross_entropy_loss`.
    """
    if logit_scale == 1.0:
        return cross_entropy_loss

    @hk.without_apply_rng
    @hk.transform
    def loss(x, y, padToken, forward):
        logits = logit_scale * forward(x).unembedded_output
        mask = jnp.ones_like(y).at[:, 0].set(0)
        pad_mask = jnp.where((x != padToken) & (y >= 0), mask, 0)
        log_probs = jax.nn.log_softmax(logits)
        one_hot = jax.nn.one_hot(y, logits.shape[-1])
        ce = -jnp.sum(one_hot * log_probs, axis=-1)
        ce = jnp.sum(ce * pad_mask, axis=-1) / jnp.maximum(jnp.sum(pad_mask, axis=-1), 1)
        return jnp.mean(ce)

    return loss


LOSSES = {"cross_entropy_loss": cross_entropy_loss}
