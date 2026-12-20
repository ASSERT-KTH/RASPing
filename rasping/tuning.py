"""Hyperparameter tuning of the repair starts (`config.TuningPilot`; F51).

Mutants and programs are chosen by hashes of their names, never by results, and the tuning
mutants are disjoint from any evaluation set built from the rest of TracrBench.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rasping import programs
from rasping.benchmarks import TRACRBENCH, Mutant
from rasping.config import THRESHOLDS, TUNING_PILOT, TrainConfig, TuningPilot


def rank(salt: str, key: str) -> str:
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def tuning_mutants(salt: str = TUNING_PILOT.salt) -> dict[str, tuple[Mutant, Mutant]]:
    """Per TracrBench program: its (order 1-2, order 3-5) tuning mutants, each the one with the
    smallest hash in its group. A program lacking a group takes its next-smallest mutant."""
    out = {}
    for program in TRACRBENCH.programs():
        ms = sorted((m for m in TRACRBENCH.mutants() if m.program == program),
                    key=lambda m: rank(salt, m.job_id))
        low = next((m for m in ms if m.mutation_order <= 2), None)
        high = next((m for m in ms if m.mutation_order >= 3), None)
        rest = [m for m in ms if m not in (low, high)]
        low = low or rest.pop(0)
        high = high or rest.pop(0)
        out[program] = (low, high)
    return out


def pilot_programs(design: TuningPilot = TUNING_PILOT) -> list[str]:
    """The pilot's TracrBench programs: attention ones first, then elementwise, each by hash."""
    attention = {r["name"]: r["uses_attention"] for r in programs.tracrbench_records() if r["included"]}
    ranked = sorted(TRACRBENCH.programs(), key=lambda p: rank(design.salt, f"program:{p}"))
    att = [p for p in ranked if attention[p]][:design.n_attention]
    ew = [p for p in ranked if not attention[p]][:design.n_elementwise]
    return att + ew


def pilot_mutants(design: TuningPilot = TUNING_PILOT) -> list[Mutant]:
    tm = tuning_mutants(design.salt)
    return [tm[p][i % 2] for i, p in enumerate(pilot_programs(design))]


@dataclass(frozen=True)
class Config:
    name: str
    learning_rate: float
    logit_scale: float
    adam_eps: float

    @property
    def settings(self) -> str:
        """The settings as a directory name: a run directory says what it ran, not which
        (provisional) config name it had."""
        return f"lr{self.learning_rate:g}_T{self.logit_scale:g}_eps{self.adam_eps:g}"

    def args(self) -> list[str]:
        return ["--learning-rate", f"{self.learning_rate:g}", "--logit-scale", f"{self.logit_scale:g}",
                "--adam-eps", f"{self.adam_eps:g}"]


def configs(design: TuningPilot = TUNING_PILOT) -> list[Config]:
    """c1 is the v2 setting; c2, c3 change only the learning rate; c4-c6 use `on_level`."""
    lr0 = TrainConfig.learning_rate
    assert lr0 in design.learning_rates
    others = [lr for lr in design.learning_rates if lr != lr0]
    out = [Config("c1", lr0, *design.off_level)]
    out += [Config(f"c{i}", lr, *design.off_level) for i, lr in enumerate(others, start=2)]
    out += [Config(f"c{i}", lr, *design.on_level) for i, lr in enumerate(design.learning_rates, start=4)]
    return out


# --------------------------------------------------------------------------- analysis


def config_name(learning_rate: float, logit_scale: float, adam_eps: float,
                design: TuningPilot = TUNING_PILOT) -> str:
    """The name (c1-c6) of a run's training settings."""
    for c in configs(design):
        if (abs(c.learning_rate - learning_rate) <= 1e-12 * c.learning_rate
                and c.logit_scale == logit_scale and c.adam_eps == adam_eps):
            return c.name
    raise KeyError(f"no config with lr={learning_rate}, T={logit_scale}, eps={adam_eps}")


def capped(runs):
    """Runs that used every epoch of their budget (hit the cap) rather than stopping early."""
    return (runs["n_epochs"] >= runs["cfg_n_epochs"]) & ~runs["stopped_early"].astype(bool)


def pilot_summary(runs):
    """Per start and config: runs, validation pass (returned weights, all val correct), test
    pass at 1.0 and 0.99, median epochs, capped share, median wall hours."""
    import pandas as pd

    df = runs.copy()
    df["config"] = [config_name(lr, t, e) for lr, t, e in
                    zip(df["cfg_learning_rate"], df["logit_scale"], df["adam_eps"])]
    df["capped"] = capped(df)
    g = df.groupby(["init", "config"])
    return pd.DataFrame({
        "runs": g.size(),
        "val_pass": g["returned_val_acc"].apply(lambda s: float((s >= 1.0).mean())),
        "test_100": g["test_accuracy"].apply(lambda s: float((s >= THRESHOLDS[1]).mean())),
        "test_99": g["test_accuracy"].apply(lambda s: float((s >= THRESHOLDS[0]).mean())),
        "median_epochs": g["n_epochs"].median(),
        "capped": g["capped"].mean(),
        "median_wall_h": g["wall_time_s"].median() / 3600,
    }).reset_index()


def calibration_survival(runs, val_curves, threshold: float = THRESHOLDS[0]):
    """Per (logit scale, Adam eps): runs (reference x seed) whose validation accuracy stays
    >= threshold at every check (the last one included) and whose returned weights do too;
    and how many end at test accuracy 1.0. `runs`/`val_curves` are the collected controls
    tables."""
    import pandas as pd

    cal = runs[runs["init"] == "compiled"].copy()
    keys = ["job_id", "init", "seed", "logit_scale", "adam_eps"]
    worst = val_curves.groupby(keys)["val_acc"].min().rename("min_val_acc").reset_index()
    cal = cal.merge(worst, on=keys, how="left")
    cal["survives"] = (cal["min_val_acc"] >= threshold) & (cal["returned_val_acc"] >= threshold)
    g = cal.groupby(["logit_scale", "adam_eps"])
    return pd.DataFrame({
        "runs": g.size(),
        "survive": g["survives"].sum(),
        "test_100": g["test_accuracy"].apply(lambda s: int((s >= THRESHOLDS[1]).sum())),
        "median_epochs": g["n_epochs"].median(),
    }).reset_index()
