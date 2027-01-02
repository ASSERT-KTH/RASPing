"""Single source of truth for paths, program lists and experiment constants.

Every script imports constants from here instead of redefining them. If you need a
new constant that more than one script uses, add it here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

# --------------------------------------------------------------------------- paths

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"  # input-output specifications (train/val/test JSONL)
RASPBUGS_DIR = REPO_ROOT / "raspbugs"  # benchmark generation pipeline + manifest
TRACRBENCH_DIR = REPO_ROOT / "tracrbench"  # second benchmark: mutants of TracrBench programs
INTERPBENCH_DIR = REPO_ROOT / "interpbench"  # mutants of InterpBench's own programs
RESULTS_DIR = REPO_ROOT / "results"  # tidy, versioned result tables (tracked)
ARTIFACTS_DIR = REPO_ROOT / "paper_artifacts"  # generated tables / figures (tracked)
RUNS_DIR = REPO_ROOT / "runs"  # raw run outputs incl. weights (gitignored)

# --------------------------------------------------------------------------- programs

#: Canonical names of the RaspBugs base programs (as used in the benchmark and results).
#: The v1 paper also had shuffle_dyck and shuffle_dyck2; they were removed (FINDINGS F35).
PROGRAMS = ("hist", "most_freq", "reverse", "sort")

#: Maximum input length (excluding BOS) of the specifications and compiled models.
MAX_LEN = 10

#: Tracr's MLP sharpness (`mlp_exactness`) for RaspBugs programs (Tracr's default is 100;
#: v1 used 120). TracrBench programs need more to compile exactly (see `TRACRBENCH`).
MLP_EXACTNESS = 120

#: Models with more parameters than this are evaluated (accuracy, validation loss, start
#: agreement) in batches of `EVAL_BATCH` examples, and decoded (`Model.predict`) in smaller
#: batches, to bound memory (F44). No current benchmark has models that large (RaspBugs and
#: TracrBench at most 2.8M, InterpBench 0.2M), so every split is evaluated at once, as in v1.
LARGE_MODEL_PARAMS = 10_000_000
EVAL_BATCH = 256

# --------------------------------------------------------------------------- TracrBench


@dataclass(frozen=True)
class TracrBenchRules:
    """How the TracrBench benchmark is built (fixed Nov 25, 2026, before any mutant was run).

    Source: github.com/HannesThurnherr/TracrBench (Thurnherr & Riesen, 2024), `eval_data.json`
    at `commit`: 101 programs with RASP code and a ground-truth Python function. A program
    is included if
      1. its RASP code runs in TracrBench's own environment (`from tracr.rasp import rasp`),
      2. compiled with `mlp_exactness`, it reproduces the ground truth on every test example,
      3. it is not trivial: neither one constant output sequence nor copying the input
         reaches `max_trivial_accuracy` exact-match accuracy on the test split,
      4. it is not a duplicate: of programs with the same source up to names, comments and
         docstrings (`programs.canonical_source`), only the first by name is kept.
    There is no size limit. (A 1.2M-parameter cap, the largest RaspBugs model, was dropped
    on Nov 25, 2026, before any mutant was generated: it had no scientific basis. Rule 4 was
    added on Nov 25, 2026, after mutants were generated but before the manifest was built or
    any repair was run. It applies in step 0, and each program's mutants are generated and
    sampled independently, so the result equals applying it before generation.)
    Mutants: buggy and representable (as RaspBugs), then at most `mutants_per_program` per
    program, stratified by mutation order (seed `sample_seed`).
    """

    repo: str = "https://github.com/HannesThurnherr/TracrBench"
    commit: str = "48abdd9749b568af1015bcee72ff19140063cc5e"
    vocab: tuple = tuple(range(10))
    mlp_exactness: float = 1000  # TracrBench's own setting; 3 programs are wrong at 120
    max_trivial_accuracy: float = 0.5
    mutants_per_program: int = 20
    sample_seed: int = 0


TRACRBENCH = TracrBenchRules()

# --------------------------------------------------------------------------- InterpBench


@dataclass(frozen=True)
class InterpBenchRules:
    """How the InterpBench benchmark is built (fixed Dec 15, 2026, before any program was imported).

    Source: github.com/FlyingPumba/InterpBench (Gupta, Arcuschin, Kwa & Garriga-Alonso, 2024;
    MIT licence) at `commit`: the RASP programs `circuits_benchmark/benchmark/cases/case_<k>.py`
    for k in `cases` (cases 40-131 are TracrBench's programs, already a benchmark here; there are
    no cases 16 and 27; the IOI cases are not RASP). Their paper says the programs were written
    with GPT-4 and that their ground truth is the program's own output.

    A case is included if
      1. it runs and compiles in our Tracr in its authors' domain: its vocabulary, maximum and
         minimum length, causal setting, and Tracr's default `mlp_exactness` (they pass none),
      2. compiled, it reproduces `rasp.evaluate` of the program on every test example,
      3. it is not trivial: neither one constant output sequence nor copying the input reaches
         `max_trivial_accuracy` exact-match accuracy on the test split,
      4. it is not a duplicate: its source with helpers inlined (`programs.canonical_source`)
         differs from every included case with a lower number and from every RaspBugs and
         TracrBench program.
    Specifications: inputs from the case's own sampler where it defines one (cases 1, 5, 17
    balance their labels), otherwise lengths and tokens drawn uniformly; outputs from
    `rasp.evaluate`; `spec_size` distinct examples (seed `spec_seed`), or every input when the
    domain is smaller; split 80/10/10. The helpers a case imports (`shift_by`, `make_hist`, ...)
    are inlined into its source, so that mutations reach them, as in RaspBugs.
    Mutants: buggy and representable (as RaspBugs), then at most `mutants_per_program` per
    program, stratified by mutation order (seed `sample_seed`).
    """

    repo: str = "https://github.com/FlyingPumba/InterpBench"
    commit: str = "220791e4a9cd29957ed5edfa445e7c09152d7298"
    cases: tuple = tuple(k for k in range(1, 40) if k not in (16, 27))
    mlp_exactness: float = 100  # Tracr's default, which InterpBench uses
    max_trivial_accuracy: float = 0.5
    spec_size: int = 50_000
    spec_seed: int = 0
    mutants_per_program: int = 20
    sample_seed: int = 0


INTERPBENCH = InterpBenchRules()

# --------------------------------------------------------------------------- labels

#: Name of the method in figure legends and table headers. The v1 paper called it
#: "GBPR"; the resubmission is expected to rename it (AE decision, Nov 2026).
METHOD_LABEL = "GBPR"

# --------------------------------------------------------------------------- evaluation

#: A program counts as repaired if its exact-sequence accuracy on held-out data
#: is at least this value.
THRESHOLD = 0.99

#: v2 tables are written at both thresholds: 0.99 (the v1 criterion) and 1.0 (exact on
#: the whole test split). GP and BFS stop only at train fitness 1.0, so the 1% allowance
#: of 0.99 helps only GBPR, and the ranking of methods changes between the two (F49).
THRESHOLDS = (0.99, 1.0)

#: v2 main reruns: starting points (`rasping.repair.INITS`), chosen from the init pilot,
#: and seeds. Results are reported as pass@1 over the seeds (`analysis.pass_at_1`).
#: soft:10 was dropped before launch (Nov 26, 2026): in the pilot it never beat rescaled
#: (pass@1 82 vs 86; equal on most_freq, worse on hist), and its pilot results stay in
#: the appendix.
V2_INITS = ("compiled", "xavier", "rescaled")
#: The init pilot's RaspBugs sample: per program, sample seed (`raspbugs.stratified_sample`,
#: drawn from the manifest before F59). 92 of its 100 mutants are RaspBugs evaluation mutants
#: (F61), so RaspBugs is also reported without them.
INIT_PILOT_SAMPLE = (25, 0)
V2_SEEDS = (0, 1, 2)

#: Symbolic baselines (GP, BFS): v2 budget in evaluated programs, chosen from a
#: calibration on the init pilot's 100 mutants (Nov 25, 2026), and the budgets reported
#: along the way (read off the same runs' histories).
BASELINE_BUDGET = 5000

#: Berzelius' CPU partition: CPU-only jobs (symbolic baselines, compilation) go here, since
#: CPU-only jobs on GPU nodes are cancelled.
CPU_PARTITION = "berzelius-cpu"
BASELINE_BUDGETS = (500, 1000, 2000, 3000, 5000)

# --------------------------------------------------------------------------- training

#: XLA flag that makes GPU training bit-reproducible, at about 1.27x the time per epoch
#: (F39). `rasping._jax_setup` adds it to XLA_FLAGS before JAX starts; no effect on CPU.
DETERMINISTIC_XLA_FLAG = "--xla_gpu_deterministic_ops=true"


#: Early-stopping patience of the v1 (TMLR) runs and of the init pilot's first round (F2).
V1_EARLY_STOPPING_PATIENCE = 50


@dataclass(frozen=True)
class TrainConfig:
    """Gradient-based repair hyperparameters (paper §5.1).

    These are the values the v1 (TMLR) runs used, except the early-stopping patience. The
    v1 runs used 50 (`V1_EARLY_STOPPING_PATIENCE`; the v1 paper text says 10). v2 uses 500,
    because at 50 compiled, rescaled and soft starts stopped too early (docs/FINDINGS.md F2).
    """

    n_epochs: int = 10_000
    batch_size: int = 256
    learning_rate: float = 1e-4
    early_stopping_patience: int = 500
    early_stopping_min_delta: float = 1e-4
    val_every: int = 10  # validation accuracy is computed every `val_every` epochs
    grad_clip_norm: float = 1.0
    # What early stopping and the returned parameters follow (F56): "val_errors" = the fewest
    # wrong validation sequences, ties broken by validation loss (from Dec 21, 2026);
    # "val_loss" = the lowest validation loss (v1, v2).
    selection: str = "val_errors"

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- controls (F51)


@dataclass(frozen=True)
class ControlsDesign:
    """Controls for audit items M3 and M4 (fixed Dec 20, 2026, before any control ran).

    Each arm trains a *correct reference program* (`reference:<program>`, the programs that
    have benchmark mutants), so nothing is tuned on evaluation mutants:

    calibration       compiled start, every `logit_scales` x `adam_eps` pair, seeds
                      `calibration_seeds`, exactly `calibration_epochs` epochs (no early
                      stopping; a correct program collapses in its first epochs, F51). Does it
                      stay correct at every validation check? Whether it collapses depends on
                      the seed (batch order), so each pair is a fraction of runs (amended
                      Dec 20, 2026, before any calibration run: was seed 0, patience 50).
    reference_xavier  Xavier weights in the reference's architecture, the v2 protocol
                      (`TrainConfig`), seeds `V2_SEEDS`: the architecture of the correct
                      program without its weights (M4).
    """

    logit_scales: tuple = (1.0, 10.0, 30.0, 100.0)
    adam_eps: tuple = (1e-8, 1e-6, 1e-4, 1e-2)
    calibration_epochs: int = 100
    calibration_seeds: tuple = (0, 1, 2)


CONTROLS = ControlsDesign()


# --------------------------------------------------------------------------- tuning (pilot)


@dataclass(frozen=True)
class TuningPilot:
    """Pilot of the hyperparameter-tuning protocol (Dec 20, 2026; F51, audit M3/M4).

    The full protocol tunes each start (compiled, rescaled, xavier) with the same grid on
    TracrBench *tuning mutants* only: per program, the mutant of order 1-2 and the mutant of
    order 3-5 with the smallest sha256(`salt`:job_id). They are never evaluation mutants. This
    pilot, run before the protocol is pre-registered, checks what happens on a few of them:

    programs   `n_attention` attention and `n_elementwise` elementwise TracrBench programs with
               mutants, the first by sha256(`salt`:program:name); the i-th uses its order 1-2
               tuning mutant if i is even, else its order 3-5 one
    configs    lr in `learning_rates` x (logit scale, Adam eps) in {(1, 1e-8) (v2), `on_level`}:
               6 configs. `on_level` comes from the calibration of the pilot's references
               (validation only, F51): the design rule (>= 90% of runs stay correct; the
               smallest eps, then the smallest T) picks T = 100 with the v2 eps. It was
               (30, 1e-6), from F51's test-split table, until that calibration (Dec 20, 2026,
               before any pilot run).
    starts     `starts`, seed `seed`, otherwise the v2 protocol (`TrainConfig`), but each run
               returns the parameters with the fewest validation errors (`selection`, F56)
    stage      run directory `runs/tuning/<stage>/`. The first pilot ("pilot", Dec 21, 2026)
               returned the lowest-validation-loss parameters; "pilot2" reruns it with F56.

    Its references (plus RaspBugs sort and hist) also run the controls calibration arm
    (`ControlsDesign`), which tests `on_level` against the other (T, eps) pairs.
    """

    salt: str = "tuning-v2"
    n_attention: int = 6
    n_elementwise: int = 2
    learning_rates: tuple = (3e-5, 1e-4, 3e-4)
    off_level: tuple = (1.0, 1e-8)
    on_level: tuple = (100.0, 1e-8)
    starts: tuple = ("compiled", "rescaled", "xavier")
    seed: int = 0
    selection: str = "val_errors"
    stage: str = "pilot2"
    calibration_extra: tuple = ("hist", "sort")


TUNING_PILOT = TuningPilot()


@dataclass(frozen=True)
class TuningDesign:
    """Pre-registered hyperparameter tuning of the repair starts (Dec 21, 2026; F57; amended
    Dec 22, 2026, F58).

    Registered after the pilots (`TuningPilot`) and before any run of it. Tunes each start
    separately so that comparing starts does not favour the one the v2 defaults suit:

    mutants    all TracrBench tuning mutants (`tuning.tuning_mutants(salt)`: 2 per program,
               116). The tuned evaluation repairs `tuning.evaluation_mutants` only, which excludes
               them and every other mutant tuned on.
               Since F59 they are drawn from the rebuilt benchmark: 63 of the first 116 stay,
               2 reuse the runs of a first-draw mutant with the same source, 51 are new; the
               pilots' mutants come from the manifest before the rule (`pilot_mutants`).
    grid       learning rate in `learning_rates`; logit scale and Adam eps fixed at
               `logit_scale`, `adam_eps` (the v2 values). The pilot found no gain from T = 100
               once runs return their fewest-error parameters (F56), at ~5x the cost (F57).
    runs       starts `starts` x grid x tuning mutants, one run each at seed `seed`, otherwise
               `TrainConfig` (selection `selection`), in `runs/tuning/<stage>/`.
    choice     made only once every run of the grid exists (a run that fails is rerun
               unchanged), and only if every run used the same other training settings. Per
               start, the learning rate with (1) the most mutants whose returned parameters
               get every validation sequence right (`returned_val_errors == 0`), then (2) the
               most whose returned parameters have validation accuracy >= 0.99, then (3) the
               lowest median over its 116 runs of epochs run (`n_epochs`, patience included),
               then (4) the smallest learning rate. Validation only: test accuracy is never
               used.
    edges      (amended, F58) registered first as "the grid is not extended". The first grid
               (3e-5, 1e-4, 3e-4) chose 3e-4, its largest rate, for every start, so it was
               extended after that result by 1e-3 and 3e-3. From then on: while the choice of
               any start is the grid's largest rate, the next rate of `extension_rates` is
               added for every start, in order; the search stops when no start's choice is the
               largest rate, or when `extension_rates` is used up (then the choice stands and
               is reported as at the edge). The smallest rate is never extended: 3e-5 was
               below 1e-4 on (1) for every start.
    evaluation each start repairs with its chosen learning rate; every other setting as above,
               seeds `V2_SEEDS` (amended Dec 23, 2026, F61: seeds 1, 2, 3,
               `EvaluationDesign`). TracrBench results exclude the tuning mutants; RaspBugs and
               InterpBench (no mutant used in tuning) test whether the choice transfers.
    """

    salt: str = TUNING_PILOT.salt
    learning_rates: tuple = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
    extension_rates: tuple = (1e-2, 3e-2)
    logit_scale: float = 1.0
    adam_eps: float = 1e-8
    starts: tuple = ("compiled", "rescaled", "xavier")
    seed: int = 0
    selection: str = "val_errors"
    stage: str = "full"


TUNING = TuningDesign()


@dataclass(frozen=True)
class GPTuningDesign:
    """Pre-registered tuning of the GP baseline (Dec 22, 2026, before any run of it; F60).

    GBPR's starts are tuned (`TuningDesign`), so the GP baseline is tuned the same way, on
    the same mutants, before either is evaluated:

    mutants    the learning-rate tuning's 116 TracrBench mutants (`tuning.all_tuning_mutants`);
               GP is evaluated on the same `tuning.evaluation_mutants`.
    grid       population size (mu = lambda) in `population_sizes` x tournament size in
               `tournament_ks`; the v1 setting (16, 3) is in the grid. Budget `budget`
               programs (`BASELINE_BUDGET`, as the v2 GP runs), 30 s evaluation timeout.
    runs       one run per (mutant, config) at seed `seed`, in `runs/gp_tuning/<stage>/`.
               Each record adds `val_acc`: the validation accuracy of the program GP
               returns (best training fitness), computed after the search, which never sees
               the validation split.
    memory     (amended Dec 23, 2026, before the choice was seen; F60) a run with a candidate
               evaluation killed for memory (F37) is rerun with more memory, up to
               `kill_limit_gb`; a candidate killed at that limit counts as unbuildable, like
               one over the 30 s timeout (one tuning mutant's mutations reach huge powers,
               `3 ** (x + 4)`, that no memory limit holds).
    choice     made only once every run of the grid exists (a run that fails is rerun
               unchanged). The config with (1) the most mutants whose returned program gets
               every validation sequence right (`val_acc == 1`), then (2) the most with
               `val_acc >= 0.99`, then (3) the lowest median over its 116 runs of programs
               generated (`num_programs`), then (4) the v1 setting if it is still tied, else
               the smallest population, then the smallest tournament. Validation only: test
               accuracy is never used.
    edges      one extension per round, population first: if the chosen population is the
               grid's smallest, the next smaller size of `extension_population_sizes` is
               added, with every tournament size; else if the chosen tournament is the
               largest, the next of `extension_tournament_ks` is added, with every
               population size. The search stops when neither applies or the extensions are
               used up (then the choice stands and is reported as at the edge). 128 is the
               upper edge: generation 0 tries up to 20 x population single-step mutants of
               the mutant (`gp.run_gp`), 2,560 of the 5,000 programs at 128, and a larger
               population could use up the budget before evolving on mutants with few
               distinct neighbours. Tournament 2 is the smallest that selects at all.
    evaluation GP repairs with the chosen config, budget `budget`, at the evaluation seeds.
    """

    population_sizes: tuple = (8, 16, 32, 64, 128)
    tournament_ks: tuple = (2, 3, 5)
    extension_population_sizes: tuple = (4,)
    extension_tournament_ks: tuple = (8,)
    v1_setting: tuple = (16, 3)
    kill_limit_gb: int = 128
    budget: int = BASELINE_BUDGET
    eval_timeout: float = 30.0
    seed: int = 0
    stage: str = "full"


GP_TUNING = GPTuningDesign()


@dataclass(frozen=True)
class EvaluationDesign:
    """The tuned evaluation (Dec 23, 2026; F61), fixed before any of its runs.

    mutants    `tuning.evaluation_mutants(benchmark)`: TracrBench minus every mutant tuned
               on (1,014), RaspBugs (805) and InterpBench (326) in full.
    starts     each start with the learning rate `TuningDesign`'s choice gave it on the 116
               tuning mutants (`learning_rates`; `results/v2/tuning/runs.csv`): compiled 3e-4,
               rescaled 3e-4, xavier 1e-3. Logit scale, Adam eps and selection as tuned.
    seeds      `seeds` = 1, 2, 3 (the user's choice before any evaluation run; F57 had
               registered `V2_SEEDS` = 0, 1, 2), none of them a tuning seed; results are
               pass@1 over the seeds.
    runs       `runs/evaluation_<benchmark>/<program>/<job_id>/<start>_<settings>_seed_<s>/`,
               otherwise `TrainConfig`.
    GP         the GP baseline repairs the same mutants at the same seeds with
               `GPTuningDesign`'s choice (F60; `results/v2/gp_tuning/runs.csv`): population
               and tournament `gp_setting`, budget, timeout and memory rule as tuned, in
               `runs/gp_evaluation_<benchmark>/` (`experiments/gp_evaluation/`).
    BFS        added Jan 2, 2027 (the user's decision, after the results; F67), for the
               reviewers' "symbolic baselines": BFS at `bfs_budget` (GP's budget) on the same
               mutants, one run each (deterministic, nothing to tune), with the symbolic
               baselines' defaults (`experiments/symbolic_baselines/run.py`), in
               `runs/symbolic_baselines[_<benchmark>]/bfs_budget<B>/`.
    """

    learning_rates: tuple = (("compiled", 3e-4), ("rescaled", 3e-4), ("xavier", 1e-3))
    seeds: tuple = (1, 2, 3)
    benchmarks: tuple = ("tracrbench", "raspbugs", "interpbench")
    gp_setting: tuple = (128, 2)
    bfs_budget: int = BASELINE_BUDGET
    logit_scale: float = TUNING.logit_scale
    adam_eps: float = TUNING.adam_eps
    selection: str = TUNING.selection

    def experiment(self, benchmark: str) -> str:
        return f"evaluation_{benchmark}"


EVALUATION = EvaluationDesign()


@dataclass(frozen=True)
class NoisePilot:
    """Exploratory pilot of a noisy start, `mixed:<a>` (F63; decided Dec 26, 2026, before any run).

    Start: sqrt(1-a) * rescaled + sqrt(a) * a Xavier draw (`Model.set_mixed_weights`), between
    rescaled (a=0) and xavier (a=1), at `alphas` x `learning_rates` (the two tuned rates). Its
    non-zero tensors stay at Xavier scale; tensors that compile to all zeros (unused layers)
    get only the noise, at sqrt(a) times Xavier scale, so a also sets how much those layers
    start switched on. References (`references`): rescaled and xavier at both rates, the tuned
    rescaled@3e-4 and xavier@1e-3 and the controls rescaled@1e-3 and xavier@3e-4, so a mixed
    arm is compared with both starts at its own rate too (the rate is not confounded).

    Mutants: development mutants (`Benchmark.dev_mutants`, built by
    `experiments/noise_pilot/build_devset.py`), never selected for any benchmark, pilot or
    tuning set: buggy, representable, distinct candidates (F59) of the programs in `programs`,
    and not equal (program, source) to any record of the current or pre-F59 manifests.
    `n_per_program` per program, one per mutation order (`stratified_ids`, seed `sample_seed`,
    in `mutants.csv.gz` order). The programs are those where tuned rescaled or xavier had
    pass@1 below 95% at threshold 1.0 in the evaluation (F61): chosen by evaluation results, so
    the pilot is development, not evaluation; InterpBench case_14 is left out (F62: no
    trained model can reach 1.0 on it).

    Readout: pass@1 at 1.0 and 0.99 per arm, paired against each reference with CIs over
    mutants and over programs. Rule: a mixed arm that beats all four references at 1.0, each
    with the program-clustered 95% CI (`cl_lo`) above zero, gets its own pre-registered full
    evaluation. Six mixed arms are read without a multiplicity correction: the pilot is
    exploratory, and a positive arm is only a candidate for that evaluation.
    """
    alphas: tuple = (0.25, 0.5, 0.75)
    learning_rates: tuple = (3e-4, 1e-3)
    references: tuple = (("rescaled", 3e-4), ("xavier", 1e-3), ("rescaled", 1e-3), ("xavier", 3e-4))
    seeds: tuple = EVALUATION.seeds
    n_per_program: int = 5
    sample_seed: int = 0
    programs: tuple = (
        # TracrBench (19)
        ("tracrbench", "check_multiple_of_first"), ("tracrbench", "compute_median"),
        ("tracrbench", "count_less_than"), ("tracrbench", "flip_halves"),
        ("tracrbench", "interleave_reverse"), ("tracrbench", "mirror_first_half"),
        ("tracrbench", "product_with_next"), ("tracrbench", "rank"),
        ("tracrbench", "remove_duplicates"), ("tracrbench", "rotate_left"),
        ("tracrbench", "scale_by_max"), ("tracrbench", "set_to_median"),
        ("tracrbench", "sorting"), ("tracrbench", "sum_of_last_two"),
        ("tracrbench", "sum_with_next"), ("tracrbench", "swap_consecutive"),
        ("tracrbench", "swap_first_last"), ("tracrbench", "swap_min_max"),
        ("tracrbench", "zero_if_less_than_previous"),
        # InterpBench (6; case_14 left out, F62)
        ("interpbench", "case_02"), ("interpbench", "case_06"), ("interpbench", "case_09"),
        ("interpbench", "case_17"), ("interpbench", "case_22"), ("interpbench", "case_25"),
    )
    logit_scale: float = EVALUATION.logit_scale
    adam_eps: float = EVALUATION.adam_eps
    selection: str = EVALUATION.selection
    experiment: str = "noise_pilot"

    def arms(self) -> list[tuple[str, float]]:
        """(init, learning rate): the references, then every mixed start."""
        return [*self.references, *((f"mixed:{a}", lr) for a in self.alphas for lr in self.learning_rates)]


NOISE_PILOT = NoisePilot()


#: The learning-rate tuning of the noisy starts (F64; decided Dec 28, 2026, before any run): the
#: references' protocol (`TuningDesign`: the 116 tuning mutants, seed, grid, edge rule F58 and
#: validation-only choice), applied to each `mixed:<a>` of the pilot (`NoisePilot.alphas`).
NOISE_TUNING = TuningDesign(starts=tuple(f"mixed:{a}" for a in NOISE_PILOT.alphas), stage="noise")


@dataclass(frozen=True)
class NoiseEvaluationDesign:
    """Evaluation of the noisy starts, each at its tuned learning rate (F64; decided Dec 28,
    2026, before any run of it).

    tuning     `NOISE_TUNING`: each `mixed:<a>` (a in `alphas`) gets the references' protocol on
               the 116 TracrBench tuning mutants, in `runs/<tuning_experiment>/`. The pilot's
               rate comparison (F63) is not used: it was on development mutants, at two rates.
    rates      `learning_rates`, (start, lr) per alpha, copied from that choice once its grid was
               complete (`experiments/noise_tuning/analyze.py`; Dec 29, 2026: 1e-3 for every
               alpha, inside the grid, so no extension; `results/v2/noise_tuning/runs.csv`).
               The launcher refuses to run while it is None.
    mutants    `tuning.evaluation_mutants(benchmark)`, as in `EvaluationDesign`. InterpBench
               first, then RaspBugs whatever InterpBench shows (the user's decision, before any
               run). TracrBench was not planned (xavier is at 97.7% there, F61); added on
               Jan 1, 2027, after both results, as a descriptive benchmark (see `descriptive`).
    runs       seeds, logit scale, Adam eps and selection as `EvaluationDesign`, in
               `runs/noise_evaluation_<benchmark>/`.
    references the tuned evaluation's runs of the same mutants and seeds (`EvaluationDesign`:
               compiled, rescaled, xavier; and the tuned GP).
    readout    pass@1 at each threshold per start; each mixed start minus rescaled and minus
               xavier, paired by mutant, with mutant- and program-clustered 95% CIs.
    rule       every alpha is reported; none is picked on these results. At threshold 1.0,
               for each of the six comparisons (every mixed start minus rescaled and minus
               xavier), all must hold (an intersection, so no multiplicity correction):
               - RaspBugs (`confirmatory`; 4 programs, too few for a program-clustered CI):
                 the mutant-level CI above zero (`ci_lo` > 0) and no program favouring the
                 reference (`programs_b_better` == 0); the clustered CI is reported.
               - InterpBench (secondary): the program-clustered CI above zero (`cl_lo` > 0).
                 Its room to improve is all in the six pilot programs (case_14 aside, F62),
                 chosen because these same reference runs fell short on them (F63), and the
                 references are reused, not rerun (the user's decision): regression to the
                 mean favours the mixed starts there.
               The headline claim "noise helps" needs RaspBugs to pass. Otherwise the result
               is reported per alpha and benchmark, as it is.
    amendment  Jan 1, 2027, after the rule failed on both benchmarks (F64): the paper reports
               every alpha as a sweep from the compiled structure (rescaled, alpha 0) to random
               (xavier, alpha 1), with compiled -> rescaled as the scale step. It is descriptive:
               no rule, no alpha picked. TracrBench is added (`descriptive`) so that the sweep
               covers all three benchmarks, with the same starts, rates, seeds and settings;
               nothing else changes. The InterpBench and RaspBugs rules stay as registered, and
               their outcome (False on both) is reported. As on InterpBench, TracrBench's room
               to improve is all in the 19 pilot programs (`NOISE_PILOT.programs`), chosen on
               these same reused reference runs: every arm is also reported over those
               programs and over the rest (regression to the mean).
    """

    alphas: tuple = NOISE_PILOT.alphas
    learning_rates: tuple | None = (("mixed:0.25", 1e-3), ("mixed:0.5", 1e-3), ("mixed:0.75", 1e-3))
    seeds: tuple = EVALUATION.seeds
    benchmarks: tuple = ("interpbench", "raspbugs", "tracrbench")
    references: tuple = ("rescaled", "xavier")
    confirmatory: str = "raspbugs"
    descriptive: tuple = ("tracrbench",)
    logit_scale: float = EVALUATION.logit_scale
    adam_eps: float = EVALUATION.adam_eps
    selection: str = EVALUATION.selection
    tuning_experiment: str = "noise_tuning"

    def starts(self) -> list[str]:
        return [f"mixed:{a}" for a in self.alphas]

    def experiment(self, benchmark: str) -> str:
        return f"noise_evaluation_{benchmark}"


NOISE_EVALUATION = NoiseEvaluationDesign()


@dataclass(frozen=True)
class SpecSizeDesign:
    """Specification size for the starts (Jan 2, 2027; the user's decision, fixed before any
    run). Answers the TMLR decision's request for the random-initialization study "across
    specification sizes" and cF3q's "needs many examples".

    benchmark  RaspBugs, its 805 evaluation mutants (`tuning.evaluation_mutants`).
    starts     rescaled, mixed:0.25 and xavier, each at its tuned rate (`EvaluationDesign`,
               `NoiseEvaluationDesign`). alpha 0.25 was picked after the evaluation (the highest
               pooled pass@1 on RaspBugs and InterpBench); this study is descriptive. compiled is
               not rerun: the v1 ablation (compiled, v1 settings) is its only spec-size data and
               is not comparable.
    sizes      `n_train` in `sizes`, validation `n_train // 8` examples; both are seeded
               subsamples of the splits (`repair --n-train/--n-val`, subsample seed = `seed`).
               N = 40,000 (validation 5,000 = 40,000 // 8) is the tuned evaluation's runs at
               `seed`, reused, not rerun.
    seed       one seed, 1 (the evaluation's first).
    training   as the tuned evaluation (selection, logit scale, Adam eps, batch size), with the
               epoch cap and the early-stopping patience scaled so that every N gets the same
               budget and patience *in gradient steps* as N = 40,000 (`epochs_and_patience`):
               an epoch is ceil(N / batch) steps, so unscaled epoch counts would give N = 100
               500 steps of patience instead of 78,500, and F2 showed short patience stops
               rescaled early but not xavier (pre-launch review). Only the data changes.
               Validation still runs every `TrainConfig.val_every` epochs.
    caveat     the subsample seed is the same for every run, so at each N all mutants of a
               program train on the same examples; mutant CIs leave out the draw of the
               specification (as in v1).
    runs       `runs/spec_size_starts/<program>/<job_id>/<start>_<settings>_n<N>_seed_<s>/`.
    readout    pass@1 at each threshold per start and N (mutant CIs), per program; test sets
               are the full test splits.
    """

    sizes: tuple = (100, 1000, 5000, 10000, 25000)
    reused_size: int = 40000
    starts: tuple = ("rescaled", "mixed:0.25", "xavier")
    seed: int = 1
    benchmark: str = "raspbugs"
    experiment: str = "spec_size_starts"

    def learning_rate(self, start: str) -> float:
        lrs = dict(EVALUATION.learning_rates) | dict(NOISE_EVALUATION.learning_rates or ())
        return lrs[start]

    def epochs_and_patience(self, n_train: int) -> tuple[int, int]:
        """(epoch cap, patience in epochs) at `n_train` with the gradient-step budget and
        patience of `TrainConfig` at `reused_size` (the tuned evaluation's N)."""
        steps = lambda n: math.ceil(n / TrainConfig.batch_size)  # noqa: E731 (train.py keeps partial batches)
        ref, here = steps(self.reused_size), steps(n_train)
        return (math.ceil(TrainConfig.n_epochs * ref / here),
                math.ceil(TrainConfig.early_stopping_patience * ref / here))


SPEC_SIZE = SpecSizeDesign()
