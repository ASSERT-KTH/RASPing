"""Gradient-based training of a compiled model: Adam + global-norm clipping + early stopping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
import time

import tqdm

from rasping.model import Model


class EarlyStopping:
    """Stop when the monitored value has not improved by `min_delta` for `patience` checks.

    Remembers the parameters (and step) of the best value seen. If `errors` is passed too
    (mode "min"; F56), stopping and selection are separate:

    - training goes on while either improves: fewer errors than ever, or a value lower by
      `min_delta` than at its last such improvement (the rule without errors, so a run trains
      at least as long as on the value alone);
    - the remembered parameters are those with the fewest errors, the lowest value among
      equal errors (`best_errors`, `best_value`).
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError(f"mode {mode} is unknown, should be 'min' or 'max'")
        self.patience = patience
        self.mode = mode
        self.min_delta = abs(min_delta) * (1 if mode == "min" else -1)
        self.monitor_op = np.less if mode == "min" else np.greater
        self.reset()

    def reset(self) -> None:
        self.counter = 0
        self.best_value = np.inf if self.mode == "min" else -np.inf
        self.best_errors = np.inf
        self.loss_ref = np.inf  # errors mode: the value at the last improvement by min_delta
        self.best_params = None
        self.best_step = None
        self.should_stop = False

    def _remember(self, value, params, step) -> None:
        self.best_value = value
        if params is not None:
            self.best_params = params
        if step is not None:
            self.best_step = step

    def __call__(self, value: float, params=None, step: int | None = None, errors: int | None = None) -> bool:
        """Record `value` (and `errors`); return True if training should stop."""
        if errors is None:
            progress = self.monitor_op(value + self.min_delta, self.best_value)
            if progress:
                self._remember(value, params, step)
        else:
            if self.mode != "min":
                raise ValueError("errors are only monitored in mode 'min'")
            loss_progress = value + self.min_delta < self.loss_ref
            if loss_progress:
                self.loss_ref = value
            progress = errors < self.best_errors or loss_progress
            if errors < self.best_errors or (errors == self.best_errors and value < self.best_value):
                self.best_errors = errors
                self._remember(value, params, step)
        if progress:
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class TrainingState(NamedTuple):
    params: hk.Params
    opt_state: optax.OptState
    step: jax.Array


@dataclass
class TrainResult:
    train_losses: list = field(default_factory=list)  # per epoch (mean over batches)
    train_accs: list = field(default_factory=list)  # per epoch, full train set
    val_losses: list = field(default_factory=list)  # per epoch
    val_accs: list = field(default_factory=list)  # every `val_every` epochs (epoch 0, 10, ...)
    # test accuracy of the parameters early stopping would return at that point (by `selection`:
    # best validation loss, or fewest errors then loss; F56) at the val_accs epochs; needs X_test
    selected_test_accs: list = field(default_factory=list)
    stopped_early: bool = False
    diverged: bool = False  # training loss became non-finite; params are the best-validation ones (F52), else the last finite ones
    best_step: Optional[int] = None
    final_step: int = 0
    trajectory: list = field(default_factory=list)  # (step, params, val_loss) if requested
    epoch_end_times: list = field(default_factory=list)  # seconds since train() started

    def history(self) -> dict:
        keys = ["train_losses", "train_accs", "val_losses", "val_accs"]
        if self.selected_test_accs:
            keys.append("selected_test_accs")
        return {k: [float(v) for v in getattr(self, k)] for k in keys}


class Trainer:
    """Supervised training of a `Model`'s weights on an encoded specification.

    The training set is reshuffled at the start of every epoch with a NumPy generator
    seeded by `seed`, so a run is reproducible given its seed and different seeds give
    different batch orders. (v1 took minibatches in the same fixed order every epoch, which
    made compiled-init runs deterministic: FINDINGS F36.) With early stopping, the
    validation loss is checked every epoch and the best parameters are restored.
    """

    def __init__(
        self,
        model: Model,
        X_train, Y_train,
        loss_fn: Any,
        n_epochs: int = 1,
        batch_size: int = 8,
        lr: float = 1e-4,
        X_val=None, Y_val=None,
        X_test=None, Y_test=None,
        early_stopping_patience: int = 0,
        early_stopping_min_delta: float = 0.0,
        val_every: int = 0,
        grad_clip_norm: float = 1.0,
        store_trajectory: bool = False,
        trajectory_store_interval: int = 10,
        wandb_run: Any = None,
        progress: bool = True,
        seed: int = 0,
        adam_eps: float = 1e-8,
        val_loss_fn: Any = None,
        selection: str = "val_loss",
    ):
        """`adam_eps` is Adam's epsilon (optax's default 1e-8 = the method). A larger one makes
        steps proportional to small gradients instead of about `lr` each (F51 control).
        `val_loss_fn` is the validation loss that early stopping and parameter selection
        monitor (default: `loss_fn`). Runs trained on a scaled loss monitor the unscaled one,
        so the stopping rule (an absolute `early_stopping_min_delta`) is the same in every
        configuration (F55). `selection` is what early stopping and the returned parameters
        follow: "val_loss" (v1, v2) or "val_errors" (the fewest wrong validation sequences,
        ties broken by validation loss; F56)."""
        if selection not in ("val_loss", "val_errors"):
            raise ValueError(f"selection {selection} is unknown, should be 'val_loss' or 'val_errors'")
        self.selection = selection
        self.model = model
        # Own stream: `seed` also seeds subsampling and re-initialisation in rasping.repair.
        self._rng = np.random.default_rng([seed, 1])
        self.X_train, self.Y_train = X_train, Y_train
        self.X_val, self.Y_val = X_val, Y_val
        self.X_test, self.Y_test = X_test, Y_test  # monitoring only, never used for decisions
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.val_every = val_every
        self.store_trajectory = store_trajectory
        self.trajectory_store_interval = trajectory_store_interval
        self.wandb_run = wandb_run
        self.progress = progress
        self.early_stopper = (
            EarlyStopping(early_stopping_patience, early_stopping_min_delta, "min")
            if early_stopping_patience > 0 else None
        )
        if self.early_stopper is not None and (X_val is None or Y_val is None):
            raise ValueError("X_val and Y_val are required for early stopping")

        optimiser = optax.chain(optax.clip_by_global_norm(grad_clip_norm), optax.adam(lr, eps=adam_eps))
        self.state = TrainingState(model.params, optimiser.init(model.params), jnp.array(0))

        loss_apply = jax.tree_util.Partial(loss_fn.apply, forward=model._forward)
        value_and_grad = jax.value_and_grad(loss_apply)

        def update(state: TrainingState, x, y, pad):
            loss, grads = value_and_grad(state.params, x, y, pad)
            updates, opt_state = optimiser.update(grads, state.opt_state)
            params = optax.apply_updates(state.params, updates)
            return TrainingState(params, opt_state, state.step + 1), loss

        self._update = jax.jit(update)
        self._loss = jax.jit(loss_apply)
        self._val_loss_apply = self._loss if val_loss_fn is None or val_loss_fn is loss_fn else \
            jax.jit(jax.tree_util.Partial(val_loss_fn.apply, forward=model._forward))

    def _val_loss(self, params):
        X, Y, pad, n = self.X_val, self.Y_val, self.model.pad_token, self.model.eval_batch
        if n is None or len(X) <= n:
            return self._val_loss_apply(params, X, Y, pad)
        # large models: the mean over sequences, accumulated in batches
        return sum(self._val_loss_apply(params, X[i:i + n], Y[i:i + n], pad) * len(X[i:i + n])
                   for i in range(0, len(X), n)) / len(X)

    def train(self) -> TrainResult:
        pad = self.model.pad_token
        res = TrainResult()
        t0 = time.time()
        if self.store_trajectory:
            res.trajectory.append((0, jax.device_get(self.state.params), self._val_loss(self.state.params)))

        prev_params = self.state.params
        epochs = tqdm.trange(self.n_epochs) if self.progress else range(self.n_epochs)
        for epoch in epochs:
            epoch_loss, n_batches = 0.0, 0
            perm = self._rng.permutation(len(self.X_train))
            X_epoch, Y_epoch = self.X_train[perm], self.Y_train[perm]
            for i in range(0, len(X_epoch), self.batch_size):
                x = X_epoch[i:i + self.batch_size]
                y = Y_epoch[i:i + self.batch_size]
                self.state, loss = self._update(self.state, x, y, pad)
                epoch_loss += loss
                n_batches += 1
                step = int(self.state.step)
                if self.store_trajectory and step % self.trajectory_store_interval == 0:
                    res.trajectory.append((step, jax.device_get(self.state.params),
                                           self._val_loss(self.state.params)))

            if not np.isfinite(float(epoch_loss)):
                res.diverged = True
                self.state = self.state._replace(params=prev_params)
                break
            prev_params = self.state.params
            res.train_losses.append(epoch_loss / n_batches)
            train_acc = self.model.accuracy(self.X_train, self.Y_train, self.state.params)
            res.train_accs.append(train_acc)

            log = {"epoch": epoch, "train_loss": res.train_losses[-1], "train_accuracy": train_acc}
            stop = False
            if (self.early_stopper is not None or self.val_every) and self.X_val is not None:
                val_loss = self._val_loss(self.state.params)
                res.val_losses.append(val_loss)
                log["val_loss"] = val_loss
                val_acc = None
                if self.val_every and epoch % self.val_every == 0:
                    val_acc = self.model.accuracy(self.X_val, self.Y_val, self.state.params)
                    res.val_accs.append(val_acc)
                    log["val_accuracy"] = val_acc
                if self.early_stopper is not None:
                    errors = None
                    if self.selection == "val_errors":
                        if val_acc is None:
                            val_acc = self.model.accuracy(self.X_val, self.Y_val, self.state.params)
                        errors = int(round((1 - float(val_acc)) * len(self.X_val)))
                    stop = self.early_stopper(val_loss, self.state.params, int(self.state.step), errors)
                if self.val_every and epoch % self.val_every == 0 and self.X_test is not None:
                    es = self.early_stopper
                    selected = es.best_params if es is not None and es.best_params is not None \
                        else self.state.params
                    res.selected_test_accs.append(self.model.accuracy(self.X_test, self.Y_test, selected))
            res.epoch_end_times.append(time.time() - t0)
            if self.wandb_run is not None:
                self.wandb_run.log({k: float(v) for k, v in log.items()}, step=int(self.state.step))

            if stop:
                res.stopped_early = True
                res.best_step = self.early_stopper.best_step
                if self.early_stopper.best_params is not None:
                    self.state = self.state._replace(params=self.early_stopper.best_params)
                    if self.store_trajectory and res.best_step is not None:
                        res.trajectory = [t for t in res.trajectory if t[0] <= res.best_step]
                break

        es = self.early_stopper
        if not res.stopped_early and es is not None and es.best_params is not None:
            # F52 (audit S2): a run that reaches the epoch cap (or diverges) returns its
            # best-validation parameters too, as an early-stopped run does (it used to return
            # its last ones).
            res.best_step = es.best_step
            self.state = self.state._replace(params=es.best_params)
            if self.store_trajectory and res.best_step is not None:
                res.trajectory = [t for t in res.trajectory if t[0] <= res.best_step]
        res.final_step = int(self.state.step)
        if self.store_trajectory and (not res.trajectory or res.trajectory[-1][0] != res.final_step):
            params = jax.device_get(self.state.params)
            res.trajectory.append((res.final_step, params, self._val_loss(params)))

        self.model.assembled.params = self.state.params
        return res
