"""Hyperparameter tuning of the repair starts (`config.TuningDesign`, `config.TuningPilot`; F51, F57).

Mutants and programs are chosen by hashes of their names, never by results, and the tuning
mutants are disjoint from any evaluation set built from the rest of TracrBench.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rasping import programs
from rasping.benchmarks import TRACRBENCH, Mutant
from rasping.config import (GP_TUNING, INIT_PILOT_SAMPLE, PROGRAMS, THRESHOLDS, TUNING, TUNING_PILOT, GPTuningDesign,
                            TrainConfig, TuningDesign, TuningPilot)


def rank(salt: str, key: str) -> str:
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def tuning_mutants(salt: str = TUNING_PILOT.salt, history: bool = False) -> dict[str, tuple[Mutant, Mutant]]:
    """Per TracrBench program: its (order 1-2, order 3-5) tuning mutants, each the one with the
    smallest hash in its group. A program lacking a group takes its next-smallest mutant.
    Drawn from the benchmark (F59); `history=True` gives the selection from the manifest as it
    was before that rule (the pilots')."""
    out = {}
    for program in TRACRBENCH.programs():
        ms = sorted((m for m in TRACRBENCH.mutants(history=history) if m.program == program),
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
    """The pilots' mutants, drawn from the manifest as it was before the distinct-mutant rule
    (F59), so they are the mutants the pilots ran."""
    tm = tuning_mutants(design.salt, history=True)
    return [tm[p][i % 2] for i, p in enumerate(pilot_programs(design))]



def init_pilot_ids() -> set[str]:
    """Job ids of the RaspBugs init pilot's 100 mutants (`config.INIT_PILOT_SAMPLE`, drawn as
    `experiments/init_pilot/launch.py` drew them, before F59). They chose the starts and the
    patience (F2), so RaspBugs is also reported without them (F61)."""
    from rasping import raspbugs

    n, seed = INIT_PILOT_SAMPLE
    return {j for p in PROGRAMS for j in raspbugs.stratified_sample(p, n, seed, history=True)}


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


def tuning_configs(design: TuningDesign = TUNING) -> list[Config]:
    """The pre-registered grid: one config per learning rate, named by its settings."""
    out = []
    for lr in design.learning_rates:
        c = Config("", lr, design.logit_scale, design.adam_eps)
        out.append(Config(c.settings, lr, design.logit_scale, design.adam_eps))
    return out


def evaluation_mutants(benchmark: str = "tracrbench", design: TuningDesign = TUNING) -> list[Mutant]:
    """The mutants a tuned evaluation repairs: RaspBugs and InterpBench in full; for TracrBench,
    the benchmark's mutants that were never tuned on, i.e. whose program and source are not
    those of a tuning mutant, of a tuning mutant drawn before the distinct-mutant rule, or of
    a pilot mutant (F59): 1,014."""
    from rasping.benchmarks import BENCHMARKS

    if benchmark != "tracrbench":
        return BENCHMARKS[benchmark].mutants()
    seen = [*all_tuning_mutants(design), *[m for v in tuning_mutants(design.salt, history=True).values() for m in v],
            *pilot_mutants()]
    seen = {(m.program, m.source) for m in seen}
    return [m for m in TRACRBENCH.mutants() if (m.program, m.source) not in seen]


def all_tuning_mutants(design: TuningDesign = TUNING) -> list[Mutant]:
    """Every tuning mutant, by program name, each program's (order 1-2, order 3-5) pair together
    (a 16-command packed queue holds 8 programs)."""
    tm = tuning_mutants(design.salt)
    return [m for p in sorted(tm) for m in tm[p]]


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


def choose_learning_rates(runs, design: TuningDesign = TUNING):
    """The pre-registered choice (`TuningDesign`): per start and learning rate, mutants whose
    returned parameters have 0 validation errors, have validation accuracy >= THRESHOLDS[0],
    and median epochs; `chosen` marks the best per start by that order, then the smallest lr.
    Only runs with the design's (logit scale, Adam eps) and selection count; a start whose grid
    is incomplete (a missing learning rate or mutant) raises rather than choose early."""
    import pandas as pd

    df = runs[(runs["logit_scale"] == design.logit_scale) & (runs["adam_eps"] == design.adam_eps)
              & (runs["cfg_selection"] == design.selection) & (runs["seed"] == design.seed)
              & runs["init"].isin(design.starts)].copy()
    # A run of a dropped duplicate is a run of the mutant the benchmark keeps (F59): same
    # program and source, hence the same compiled model, data and run; the job id only names it.
    df["job_id"] = [TRACRBENCH.duplicate_of(j) or j if j in TRACRBENCH else j for j in df["job_id"]]
    fixed = [c for c in df.columns if c.startswith("cfg_") and c not in ("cfg_learning_rate", "cfg_selection")]
    for col in fixed + ["n_train", "n_val"]:
        if col in df and df[col].nunique(dropna=False) > 1:
            raise ValueError(f"the grid mixes training settings: {col} = {sorted(df[col].astype(str).unique())}")
    ids = {m.job_id for m in all_tuning_mutants(design)}
    rows = []
    for init in design.starts:
        for lr in design.learning_rates:
            r = df[(df["init"] == init) & (abs(df["cfg_learning_rate"] - lr) <= 1e-12 * lr)
                   & df["job_id"].isin(ids)]  # runs of other mutants do not count
            if set(r["job_id"]) != ids or len(r) != len(ids):
                raise ValueError(f"{init} lr={lr:g}: {len(r)} runs of {r['job_id'].nunique()} mutants, "
                                 f"expected one run of each of the {len(ids)} tuning mutants")
            rows.append({"init": init, "learning_rate": lr, "runs": len(r),
                         "val_100": int((r["returned_val_errors"] == 0).sum()),
                         "val_99": int((r["returned_val_acc"] >= THRESHOLDS[0]).sum()),
                         "median_epochs": float(r["n_epochs"].median()),
                         "test_100": int((r["test_accuracy"] >= THRESHOLDS[1]).sum()),
                         "test_99": int((r["test_accuracy"] >= THRESHOLDS[0]).sum())})
    out = pd.DataFrame(rows)
    order = out.sort_values(["init", "val_100", "val_99", "median_epochs", "learning_rate"],
                            ascending=[True, False, False, True, True])
    out["chosen"] = out.index.isin(order.groupby("init").head(1).index)
    return out


def next_extension(choice, design: TuningDesign = TUNING) -> float | None:
    """The amended edge rule (`TuningDesign`, F58): the next rate of `extension_rates` to add
    if any start's chosen rate is the grid's largest, else None (also when none is left)."""
    top = max(design.learning_rates)
    if not (choice["chosen"] & (abs(choice["learning_rate"] - top) <= 1e-12 * top)).any():
        return None
    return next((lr for lr in design.extension_rates if lr > top), None)


# --------------------------------------------------------------------------- GP baseline


def gp_configs(design: GPTuningDesign = GP_TUNING) -> list[tuple[int, int]]:
    """The GP grid: (population size, tournament size) pairs."""
    return [(p, k) for p in design.population_sizes for k in design.tournament_ks]


def gp_run_name(population_size: int, tournament_k: int, design: GPTuningDesign = GP_TUNING) -> str:
    return f"gp_pop{population_size}_k{tournament_k}_budget{design.budget}_seed{design.seed}"


def choose_gp(runs, design: GPTuningDesign = GP_TUNING):
    """The pre-registered GP choice (`GPTuningDesign`): per (population, tournament), mutants
    whose returned program has validation accuracy 1 and >= THRESHOLDS[0], and the median
    programs generated; `chosen` marks the best by that order, then the v1 setting, then the
    smallest population, then the smallest tournament. `runs` has one row per record (`job_id`,
    `population_size`, `tournament_k`, `budget`, `seed`, `eval_timeout`, `val_acc`,
    `num_programs`, `test_acc`, `num_killed`). Raises if the grid is incomplete or a run had a
    worker killed below `kill_limit_gb` (F37: rerun it with more memory) or a validation
    evaluation killed (below the limit) or timed out; a returned program that fails to build on validation, or no program at all
    (`val_error` "error" or "no_program"), counts as not repaired."""
    import pandas as pd

    df = runs[(runs["budget"] == design.budget) & (runs["seed"] == design.seed)
              & (runs["eval_timeout"] == design.eval_timeout)].copy()
    ids = {m.job_id for m in all_tuning_mutants()}
    df = df[df["job_id"].isin(ids)]  # runs of other mutants do not count
    # A worker killed for memory (F37) below the design's limit: rerun with more memory. At the
    # limit, the killed candidate counts as unbuildable (GPTuningDesign, memory).
    mem = df["mem_limit_gb"] if "mem_limit_gb" in df else pd.Series(float("nan"), index=df.index)
    below = ~(mem.astype(float) >= design.kill_limit_gb)
    if "num_killed" in df and ((df["num_killed"].fillna(0) > 0) & below).any():
        bad = df.loc[(df["num_killed"].fillna(0) > 0) & below, ["job_id", "population_size", "tournament_k"]]
        raise ValueError(f"{len(bad)} runs had workers killed (F37) below {design.kill_limit_gb} GB; "
                         f"rerun them with --mem-gb {design.kill_limit_gb}:\n{bad}")
    # A validation evaluation killed (F37, below the limit) or timed out says nothing about the program: rerun.
    vbad = df["val_error"].eq("timeout") | (df["val_error"].eq("killed") & below) if "val_error" in df else None
    if vbad is not None and vbad.any():
        bad = df.loc[vbad, ["job_id", "population_size", "tournament_k", "val_error"]]
        raise ValueError(f"{len(bad)} runs' validation evaluation was killed or timed out; delete and rerun them:\n{bad}")
    rows = []
    for p, k in gp_configs(design):
        r = df[(df["population_size"] == p) & (df["tournament_k"] == k)]
        if set(r["job_id"]) != ids or len(r) != len(ids):
            raise ValueError(f"pop={p} k={k}: {len(r)} runs of {r['job_id'].nunique()} mutants, "
                             f"expected one run of each of the {len(ids)} tuning mutants")
        val = r["val_acc"].astype(float).fillna(-1.0)  # no validation accuracy: not repaired
        rows.append({"population_size": p, "tournament_k": k, "runs": len(r),
                     "val_100": int((val >= THRESHOLDS[1]).sum()),
                     "val_99": int((val >= THRESHOLDS[0]).sum()),
                     "median_programs": float(r["num_programs"].median()),
                     "test_100": int((r["test_acc"] >= THRESHOLDS[1]).sum()),
                     "test_99": int((r["test_acc"] >= THRESHOLDS[0]).sum())})
    out = pd.DataFrame(rows)
    out["not_v1"] = [(p, k) != tuple(design.v1_setting) for p, k in zip(out["population_size"], out["tournament_k"])]
    order = out.sort_values(["val_100", "val_99", "median_programs", "not_v1", "population_size", "tournament_k"],
                            ascending=[False, False, True, True, True, True])
    out["chosen"] = out.index == order.index[0]
    return out.drop(columns="not_v1")


def next_gp_extension(choice, design: GPTuningDesign = GP_TUNING) -> dict | None:
    """The GP edge rule (`GPTuningDesign`), one extension per round, population first:
    {"population_size": p} or {"tournament_k": k} to add to the grid, or None (the choice is
    inside the grid, at the upper population edge, or no extension is left)."""
    c = choice[choice["chosen"]].iloc[0]
    pops, ks = design.population_sizes, design.tournament_ks
    if c["population_size"] == min(pops):
        p = next((x for x in sorted(design.extension_population_sizes, reverse=True) if x < min(pops)), None)
        if p is not None:
            return {"population_size": p}
    if c["tournament_k"] == max(ks):
        k = next((x for x in sorted(design.extension_tournament_ks) if x > max(ks)), None)
        if k is not None:
            return {"tournament_k": k}
    return None
