"""A RASP program compiled by Tracr into a Transformer, and helpers around it."""

from __future__ import annotations

import contextlib
import itertools
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from rasping import _jax_setup  # noqa: F401  (must precede any JAX use)

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from tracr.compiler import compiling
from tracr.compiler import expr_to_craft_graph as _e2c
from tracr.rasp import rasp

from rasping.config import EVAL_BATCH, LARGE_MODEL_PARAMS, MLP_EXACTNESS
from rasping.metrics import exact_match_accuracy

# Tracr labels an unnamed expression `<name>_<id>` from a global counter, and orders the
# residual stream by label. Ids that gain a digit (hist_9 -> hist_10) reorder it, so the same
# program compiled later in a process got a different layout (F50). Ids that all have the
# same number of digits sort in creation order, which is the same for every compile.
rasp.RASPExpr._ids = itertools.count(10**9)

#: Init schemes for `Model.set_random_weights` (fan-in/fan-out as in Haiku's VarianceScaling).
INIT_SCHEMES = ("lecun", "xavier", "kaiming", "unit-normal")

#: Tracr's sharpness constants. `mlp_exactness` scales the numerical MLPs (the default is
#: RaspBugs'; each program carries its own, see `programs.Program.mlp_exactness`);
#: `softmax_coldness` scales attention logits (hard-coded to 100 inside Tracr).
SOFTMAX_COLDNESS = 100


@contextlib.contextmanager
def _softmax_coldness(coldness: float):
    """Temporarily override the attention coldness Tracr hard-codes (100)."""
    if coldness == SOFTMAX_COLDNESS:
        yield
        return
    attn, width = _e2c.categorical_attn.categorical_attn, _e2c.selector_width.selector_width
    _e2c.categorical_attn.categorical_attn = lambda *a, **k: attn(*a, **{**k, "softmax_coldness": coldness})
    _e2c.selector_width.selector_width = lambda *a, **k: width(*a, **{**k, "softmax_coldness": coldness})
    try:
        yield
    finally:
        _e2c.categorical_attn.categorical_attn, _e2c.selector_width.selector_width = attn, width


class Model:
    """A Tracr-compiled RASP program.

    Attributes:
        sop:       the RASP program
        vocab:     input vocabulary (set)
        max_len:   maximum input length (BOS excluded)
        name:      program name
        causal:    compiled with causal attention (each position sees only its prefix)
        assembled: Tracr's `AssembledTransformerModel` (holds `params` and encoders)
    """

    def __init__(self, sop: rasp.SOp, vocab: Iterable, max_len: int, name: str,
                 mlp_exactness: float = MLP_EXACTNESS, softmax_coldness: float = SOFTMAX_COLDNESS,
                 causal: bool = False):
        """Compile `sop`. Lower `mlp_exactness`/`softmax_coldness` give softer weights that
        approximate the program less exactly (same architecture); the defaults are exact.
        `causal` masks attention to each position's prefix (most InterpBench cases)."""
        self.sop = sop
        self.vocab = set(vocab)
        self.max_len = max_len
        self.name = name
        self.causal = causal
        self.mlp_exactness, self.softmax_coldness = mlp_exactness, softmax_coldness
        with _softmax_coldness(softmax_coldness):
            self.assembled = compiling.compile_rasp_to_model(
                sop, self.vocab, max_len, causal=causal, compiler_bos="BOS", mlp_exactness=mlp_exactness
            )
        self._prng_key = jax.random.key(666)
        self.forward_fn = hk.without_apply_rng(hk.transform(self._forward))
        self._jit_accuracy = jax.jit(self._accuracy)
        #: examples per evaluation batch: None (a whole split at once) up to LARGE_MODEL_PARAMS
        self.eval_batch = None if self.n_params <= LARGE_MODEL_PARAMS else EVAL_BATCH

    # ----------------------------------------------------------------- forward pass

    def _forward(self, x):
        compiled = self.assembled.get_compiled_model()
        compiled.use_unembed_argmax = False
        compiled.pad_token = self.pad_token
        return compiled(x, use_dropout=False)

    def forward(self, x, params=None):
        """Model output for encoded inputs `x` (uses the current params by default)."""
        return self.forward_fn.apply(self.params if params is None else params, x)

    @property
    def params(self) -> hk.Params:
        return self.assembled.params

    @property
    def pad_token(self) -> int:
        return self.assembled.input_encoder.encoding_map["compiler_pad"]

    @property
    def n_params(self) -> int:
        return int(sum(t.size for layer in self.params.values() for t in layer.values()))

    # ----------------------------------------------------------------- weights

    def set_prng_key(self, seed: int) -> None:
        self._prng_key = jax.random.key(seed)

    def set_random_weights(self, scheme: str = "xavier", mean: float = 0.0, std: float = 1.0) -> None:
        """Re-initialize all weights, keeping the compiled architecture.

        Fan-scaled schemes draw each >=2-D tensor from N(0, s^2) and zero the biases:
          "lecun"   s^2 = 1 / fan_in            (Haiku's hk.Linear default)
          "xavier"  s^2 = 2 / (fan_in + fan_out) (Glorot & Bengio 2010)
          "kaiming" s^2 = 2 / fan_in             (He et al. 2015)
        with fan_in = prod(shape[:-1]) and fan_out = shape[-1].
        "unit-normal" draws every parameter from N(mean, std^2); not fan-scaled, it
        starts these models numerically broken (kept for the historical baseline).
        """
        self._prng_key, key = jax.random.split(self._prng_key)
        seq = hk.PRNGSequence(key)

        if scheme == "unit-normal":
            new = jax.tree_util.tree_map(
                lambda p: jax.random.normal(next(seq), p.shape) * std + mean, self.params
            )
        elif scheme in ("lecun", "xavier", "kaiming"):

            def init_one(p):
                if len(p.shape) < 2:
                    return jnp.zeros(p.shape, dtype=p.dtype)
                fan_in, fan_out = int(np.prod(p.shape[:-1])), int(p.shape[-1])
                var = {"lecun": 1.0 / fan_in, "xavier": 2.0 / (fan_in + fan_out),
                       "kaiming": 2.0 / fan_in}[scheme]
                return jax.random.normal(next(seq), p.shape, dtype=p.dtype) * np.sqrt(var)

            new = jax.tree_util.tree_map(init_one, self.params)
        else:
            raise ValueError(f"Unknown init scheme {scheme!r}; choose from {INIT_SCHEMES}")
        self.assembled.params = new

    def set_shuffled_weights(self) -> None:
        """Permute the entries of every tensor independently (keeps each tensor's values,
        scale and sparsity; destroys the compiled structure)."""
        self._prng_key, key = jax.random.split(self._prng_key)
        seq = hk.PRNGSequence(key)
        self.assembled.params = jax.tree_util.tree_map(
            lambda p: jax.random.permutation(next(seq), jnp.ravel(p)).reshape(p.shape), self.params)

    def set_rescaled_weights(self) -> None:
        """Keep the compiled structure at Xavier scale: rescale every >=2-D tensor to the
        standard deviation Xavier init would give it and zero the biases (as "xavier" does).
        Deterministic; all-zero tensors stay zero."""

        def rescale(p):
            if len(p.shape) < 2:
                return jnp.zeros(p.shape, dtype=p.dtype)
            std = float(jnp.std(p))
            if std == 0.0:
                return p
            fan_in, fan_out = int(np.prod(p.shape[:-1])), int(p.shape[-1])
            return p * (np.sqrt(2.0 / (fan_in + fan_out)) / std)

        self.assembled.params = jax.tree_util.tree_map(rescale, self.params)

    def set_mixed_weights(self, alpha: float) -> None:
        """Compiled structure plus noise (F63): every >=2-D tensor becomes
        sqrt(1 - alpha) * rescaled + sqrt(alpha) * xavier draw, so its scale stays at Xavier's
        (the two parts are independent); biases are zeroed. alpha = 0 is "rescaled", alpha = 1
        is "xavier" (up to the draw). All-zero compiled tensors get only the noise part."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.set_rescaled_weights()
        rescaled = self.params
        self.set_random_weights("xavier")
        noise = self.params
        a, b = float(np.sqrt(1.0 - alpha)), float(np.sqrt(alpha))
        self.assembled.params = jax.tree_util.tree_map(
            lambda r, x: (a * r + b * x) if len(r.shape) >= 2 else jnp.zeros(r.shape, dtype=r.dtype),
            rescaled, noise)

    def set_weights(self, params: hk.Params) -> None:
        """Replace the weights; structure and shapes must match the compiled model."""
        cur = self.params
        assert set(params) == set(cur), f"Parameter structure mismatch: {set(params)} vs {set(cur)}"
        for k in params:
            assert set(params[k]) == set(cur[k]), f"Sub-parameter mismatch in {k}"
            for s in params[k]:
                assert params[k][s].shape == cur[k][s].shape, f"Shape mismatch for {k}/{s}"
        self.assembled.params = params

    def save(self, path: str | Path) -> Path:
        """Save params to `path` (a directory gets `model.npy`)."""
        path = Path(path)
        if path.suffix != ".npy":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "model.npy"
        np.save(path, self.params)
        return path

    def load(self, path: str | Path) -> None:
        """Load params saved by `save` (or the trainer) from a file or run directory."""
        path = Path(path)
        if path.is_dir():
            path = path / "model.npy"
        self.set_weights(np.load(path, allow_pickle=True).item())

    # ----------------------------------------------------------------- evaluation

    def apply(self, inp: list) -> list:
        """Decoded output for one raw input sequence (with BOS)."""
        return self.assembled.apply(inp).decoded

    def evaluate(self, data: list[tuple[list, list]]) -> np.ndarray:
        """Per-example exact-match correctness (bool array), decoding one example at a time.

        Slow but independent of the encoding path; compares every position, BOS included.
        """
        out = np.zeros(len(data), dtype=bool)
        for i, (inp, target) in enumerate(data):
            pred = self.apply(inp)
            out[i] = all(pred[j] == target[j] for j in range(len(target)))
        return out

    def predict(self, inputs: list[list], batch_size: int | None = None) -> list[list]:
        """Decoded output sequences (BOS position included) for raw inputs (BOS first), in
        batches. Only the inputs are encoded, so any target can be compared against the result.

        The default batch size is 1024 for models up to `LARGE_MODEL_PARAMS` and shrinks in
        proportion above that (a 75M-parameter model: 137), to bound memory."""
        if batch_size is None:
            batch_size = max(1, min(1024, int(1024 * LARGE_MODEL_PARAMS / self.n_params)))
        width = self.max_len + 1
        dec = self.assembled.output_encoder.decode
        out = []
        for i in range(0, len(inputs), batch_size):
            chunk = inputs[i:i + batch_size]
            x = [list(s) + ["compiler_pad"] * (width - len(s)) for s in chunk]
            X = jnp.array([self.assembled.input_encoder.encode(s) for s in x])
            logits = self.forward(X).unembedded_output
            # Tracr squeezes the output axis when the output space has a single value
            ids = np.zeros(X.shape, int) if logits.ndim == 2 else np.asarray(jnp.argmax(logits, -1))
            out += [dec(list(r[:len(s)])) for r, s in zip(ids, chunk)]
        return out

    def exact_match(self, data: list[tuple[list, list]]) -> np.ndarray:
        """Per-example exact-match correctness (bool array), BOS excluded, batched (`predict`).

        Positions whose target is None (`data.UNSCORED`) don't count."""
        preds = self.predict([x for x, _ in data])
        return np.array([len(p) == len(y) and all(t is None or q == t for q, t in zip(p[1:], y[1:]))
                         for p, (_, y) in zip(preds, data)], dtype=bool)

    def _accuracy(self, params, x, y):
        logits = self.forward_fn.apply(params, jnp.array(x)).unembedded_output
        return exact_match_accuracy(logits, x, y, self.pad_token)

    def accuracy(self, X, Y, params=None) -> float:
        """Exact-sequence-match accuracy on encoded data (BOS and padding masked), in batches
        of `eval_batch` examples for large models."""
        params = self.params if params is None else params
        n = self.eval_batch
        if n is None or len(X) <= n:
            return self._jit_accuracy(params, X, Y)
        correct = sum(round(float(self._jit_accuracy(params, X[i:i + n], Y[i:i + n])) * len(X[i:i + n]))
                      for i in range(0, len(X), n))
        return correct / len(X)

    # ----------------------------------------------------------------- comparison

    def diff(self, other: "Model") -> "ModelDiff":
        """Compare architectures (parameter names) and, if equal, weights."""
        a, b = self.params, other.params
        keys = sorted(set(a) | set(b))
        same, diff, lines = [], [], []
        for k in keys:
            if k in a and k in b:
                same.append(k)
                lines.append(f" {k}")
            else:
                diff.append(k)
                lines.append(f"{'-' if k in a else '+'}{k}")
        if diff:
            return ModelDiff(DiffType.ARCH_DIFF, same, diff, "\n".join(lines))

        same, lines = [], []
        for k in a:
            for s in a[k]:
                if jnp.array_equal(a[k][s], b[k][s]):
                    same.append((k, s))
                    lines.append(f" {k}/{s}")
                else:
                    diff.append((k, s))
                    lines.append(f"±{k}/{s}")
        if diff:
            return ModelDiff(DiffType.WEIGHT_DIFF, same, diff, "\n".join(lines))
        return ModelDiff(DiffType.NO_DIFF, same, diff, None)


class DiffType(Enum):
    ARCH_DIFF = 1
    WEIGHT_DIFF = 2
    NO_DIFF = 3


@dataclass
class ModelDiff:
    diff_type: DiffType
    equal: list = field(default_factory=list)
    diff: list = field(default_factory=list)
    diff_str: str | None = None

    def proportion_diff(self) -> float:
        return len(self.diff) / (len(self.equal) + len(self.diff))

    def to_dict(self) -> dict:
        return {"diff_type": self.diff_type.name, "equal": self.equal, "diff": self.diff,
                "diff_str": self.diff_str}

    def __str__(self) -> str:
        return self.diff_str or ""


def compile_program(program: str, source: str | None = None, max_len: int | None = None) -> Model:
    """Compile a base program (reference source by default) or a mutant's source."""
    from rasping import programs

    p = programs.get(program)
    max_len = p.max_len if max_len is None else max_len
    sop = programs.build_sop(source if source is not None else programs.reference_source(p.name),
                             p.name, max_len)
    return Model(sop, p.vocab, max_len, p.name, mlp_exactness=p.mlp_exactness, causal=p.causal)
