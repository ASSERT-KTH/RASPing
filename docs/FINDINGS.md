# Findings log

Bugs, paper↔code inconsistencies and methodological issues found while cleaning up the
repository after the TMLR decision (Nov 2026). Every entry that changes code links the
commit that fixed it and lists which results/paper artifacts it invalidates.

The submitted state of the code is tagged `tmlr-submission-1`; the numbers in the submitted
paper are frozen in `results/v1_tmlr/` and checked by `tests/test_paper_numbers.py`.

**Status legend**
- `open` — found, not yet fixed
- `fixed` — code fixed; affected results need a rerun to change (see *Invalidates*)
- `fixed+rerun` — code fixed and affected results regenerated
- `paper` — no code change needed, but the paper text must be updated
- `wontfix` — documented, deliberately kept (with reason)
- `obsolete` — no longer applies (the code or data it concerns was removed)

Paper references are to the TMLR submission (`paper.pdf`, rejected Nov 2026).

Raw v1 data (run directories with weights, raw cosmic-ray outputs, trajectories) was
archived on Nov 24, 2026 as `worktree.tar.zst` (24.7 GB raw, 3.4 GB compressed) together
with a full mirror of the pre-rewrite git history; see the README for where it lives.

---

## Summary: what this means for the resubmission

**Reruns needed (results in `results/v1_tmlr/` no longer match the code):**

| Results | Why | Findings |
|---|---|---|
| All GP / BFS runs (Figs 4–5, Table 8 baseline columns) | budget-only BFS, train-only fitness, no test tie-breaks, failures counted, `MAX_LEN`, timestamps | F3, F5, F11, F18, F29, F30, F31 |
| Spec-size ablation (Table 8, Fig 8) | N=40,000 inside the 500k-step budget; 1,000-program baselines | F8 |
| Main GBPR runs (Table 1/5, Figs 3–5, 7) | not invalidated numerically; rerun to get selected-test curves, measured times and full-test "before" accuracies for Figs 3–5/7, and seeded batch order so seeds give uncertainty estimates | F4, F7, F16, F18, F36 |

The Dyck programs (App. C, Tables 6–7) were removed from RaspBugs (F35), so their reruns
(F1, F28) are no longer needed.

**Paper text to change regardless of reruns:** early-stopping patience is 50 (F2); RaspBugs
is now 847 mutants of four programs, and the paper must say why the Dyck programs were
dropped (F35); state the benchmark rule — buggy mutants whose compiled output vocabulary
can represent the correct outputs — and that it favours GBPR over GP/BFS (F6); oracle accuracy was on 50
samples (F7); list all six mutant statuses (F19); Fig 4's GBPR axis is evaluations every
10 epochs, not gradient steps (F16); §5.3 quotes test-based GBPR rates next to a
validation-based curve (F4); Table 8's bold entry at order 4, N=10k is wrong (F27).

**Not affected:** every number in the submitted paper was reproduced exactly from the raw
runs (`tests/test_paper_numbers.py`); the refactored code reproduces the v1 code's compiled
weights and training numerics (`tests/test_golden.py`).

---

## Data and benchmark

### F1 — Dyck-2 specification never contains inputs longer than 8 — `obsolete` (F35)
- **Evidence:** `src/functions.py:71` — `generateData(exhaustive=True)` enumerates inputs in
  order of length and returns `data[:size]` *before* shuffling. For `shuffle_dyck2` with
  n=50,000 and max_len=10, every input in `data/shuffle_dyck2_*.jsonl` has length 2–8.
- **Paper:** §4 says input lengths are sampled between 2 and 10.
- **Invalidates:** all `shuffle_dyck2` results (App. C Tables 6–7; spec-size Dyck runs).
- **Fix (see commit "Fix specification generation"):** exhaustive enumerations larger than
  the requested size are sampled with a seeded, length-stratified draw
  (`rasping/data.py::_sample_by_length`); `data/shuffle_dyck2_*.jsonl` regenerated (seed 0):
  lengths 2–10 now present (train: 12/52/219/806/3349 at lengths 2–6, ~8.9k each at 7–10).
  Balanced strings remain rare (0.5%), as before. The golden `shuffle_dyck2` training entry
  was re-recorded. Mutant membership is unaffected (labels depend only on the program).
- **Obsolete:** the Dyck programs were removed from RaspBugs (F35). The length-stratified
  sampler stays in `rasping/data.py`, since exhaustive generation uses it for every program.

### F6 — The 1,466-mutant benchmark is defined by a join with GBPR results — `fixed` (rule made explicit)
- **Evidence:** `experiments/mutation/raspbugs.ipynb` inner-joins
  `aggregated_mutations.json` (1,773 `BUGGY_MODEL` rows) with
  `train_mutations/analysis_outputs/all_test_accuracies.csv` (GBPR results) to produce
  `raspbugs.json`. 307 buggy mutants are dropped; ~100 are explained by duplicate sources,
  the rest are undocumented and skew toward reverse/sort/hist at orders 3–5. Every
  experiment script loads `aggregated_mutations.json` instead and re-filters (or doesn't).
- **Root cause (verified Nov 24, 2026):** v1 trained *all* 1,773 buggy mutants; 306 of the 307
  without a result have a compiled **output vocabulary that cannot represent the correct
  outputs** (hist 48, most_freq 62, reverse 84, sort 77, shuffle_dyck 14, shuffle_dyck2 21),
  so encoding the specification raised and the training job crashed. Every one of the 1,466
  benchmark mutants is representable. The remaining mutant (shuffle_dyck2, representable)
  failed for an unknown reason. So v1 RaspBugs = "buggy mutants whose compiled architecture
  can represent the target" — a sensible but undocumented filter that only applies to GBPR:
  GP/BFS could repair the excluded mutants, so excluding them from the comparison favours GBPR.
- **Invalidates:** benchmark size and composition (§4, every table); the GBPR-vs-symbolic
  comparison (§5.3) should either include the 306 (GBPR counted as failing) or state the filter.
- **Decision (Nov 24, 2026):** keep the v1 set of mutants, with the rule stated explicitly:
  *buggy mutants whose compiled output vocabulary can represent the specification's outputs*.
  Sound because the baselines are evaluated on the same set. The paper must state the rule
  and that it excludes mutants GP/BFS might repair. Later the same day the Dyck programs
  were removed (F35). For the four remaining programs the rule reproduces v1 membership
  exactly (847 mutants, no exceptions), as the earlier slow test on all 1,773 buggy mutants showed.
- **Fix:** `data.unrepresentable_outputs()` implements the rule. `raspbugs/build_manifest.py`
  applies it. Run on the raw v1 cosmic-ray outputs of the four programs, it reproduces
  `raspbugs.jsonl.gz` byte for byte (decompressed), verified Nov 24, 2026 (F35). `tests/test_raspbugs.py::test_benchmark_rule` (slow) checks that every
  benchmark mutant is representable, and `rasping.repair` refuses a mutant that is not.

### F35 — RaspBugs redefined: one benchmark, four programs, 847 mutants — `paper`
- **Why:** the Dyck programs (shuffle_dyck, shuffle_dyck2) output almost only zeros, so
  ≥99% exact-match accuracy is uninformative for them. The all-zero predictor passes it on
  Dyck-2 (reviewer npsX). The v1 paper had already moved them to App. C and evaluated on
  the other four programs (847 mutants), so "RaspBugs = 1,466" and "evaluation = 847" did
  not match, which confused reviewers. Decision (Nov 24, 2026): drop them from the benchmark
  entirely, keep a single benchmark version, and don't preserve backwards compatibility.
- **Change:** `raspbugs/raspbugs.jsonl.gz` holds exactly the 847 benchmark mutants (hist 46,
  most_freq 284, reverse 268, sort 249). `rasping.raspbugs.mutants()` has no subsets or
  versions. Deleted:
  - the Dyck programs: sources, oracle tests, generators, `data/` specifications and the
    golden entries;
  - the Dyck metrics, `experiments/dyck/`, `results/v1_tmlr/dyck/` and Tables 6–7 in
    `paper_artifacts/v1_tmlr/`;
  - the one-off `scripts/freeze_v1_results.py`, which would rewrite them. It remains in git
    history (commit 992e2c0).

  The analyses read v1 mutant metadata from the frozen `results/v1_tmlr/mutants.csv`, so
  every other v1 table and figure still reproduces byte for byte. The v1 tables keep their
  Dyck rows, which the analyses filter out.
- **Obsoletes:** F1, F28, and the Dyck-2 exception in F6.
- **Paper:** §4 should give 847 mutants of four programs and explain why the Dyck programs
  were excluded. App. C can go or shrink to that explanation. The 1,466 figure appears in the
  arXiv version and the reviews, so the paper should say the benchmark was redefined.
- **Also check:** the spec-size ablation's v1 runs included shuffle_dyck2. The analysis already
  restricted them to the four programs, so Table 8 is unaffected.

### F7 — "Buggy" label decided on only 50 test samples — `fixed` (pipeline)
- **Evidence:** `experiments/mutation/tests/test.py:29` loads `data/<prog>_test.jsonl[:50]`.
  The pre-repair accuracy stored in `execution_result.accuracy` (and plotted as "Before GBPR"
  in Figs 3 and 7) is also computed on these 50 samples, whereas post-repair accuracy is on
  the full 5,000-sample test split.
- **Paper:** §4 says a buggy program must be incorrect on the input-output specification.
- **Invalidates:** benchmark membership (mutants correct on the 50 but wrong elsewhere are
  mislabelled `CORRECT_MODEL`); the "before" histograms and the "min/median/mean" statistics
  in §4.
- **Fix:** the oracle uses the whole test split for future benchmark builds; repair runs
  record the compiled mutant's accuracy on the full test split (`initial_test_accuracy`),
  which Figs 3/7 use for v2. v1 membership is kept (decision Nov 24, 2026): a mutant wrong
  on one of the 50 samples is buggy on the full specification too, so no v1 mutant is
  mislabelled; only bugs invisible on those 50 samples may be missing.

### F19 — Undocumented mutant statuses — `fixed`
- **Evidence:** `aggregated_mutations.json` has, besides the four statuses described in §4,
  `UNKNOWN_FAILURE` (362) and `TIMEOUT` (78).
- **Fix:** documented in `raspbugs/README.md` (UNKNOWN_FAILURE = no oracle output); the paper
  should list all six.

## Training (GBPR)

### F2 — Early-stopping patience: paper says 10, code used 50; v2 uses 500 — `paper`
- **Evidence:** `experiments/train_mutations/train_mutations.py:170` CLI default
  `early_stopping_patience=50`; no launcher overrides it (the function default of 10 at :37
  is never reached). `launch_random_init_baseline.py:11-12` confirms 50.
- **Paper:** §5.1 "validation loss improvement < 1e-4 for 10 epochs".
- **Decision (Nov 24, 2026):** keep 50 (`config.TrainConfig`); correct the paper text to 50.
- **Revised (Nov 26, 2026): v2 uses patience 500**, with the 10,000-epoch cap unchanged
  (`TrainConfig.early_stopping_patience`; v1's 50 is `V1_EARLY_STOPPING_PATIENCE`).
  - **Evidence:** the init pilot's first round (100 RaspBugs mutants, seed 0, patience 50)
    stopped every most_freq run early, at median test accuracy 0.88–0.96. A rerun of four
    arms at patience 500 (array 18472838) repaired:

    | Start | Patience 50 | Patience 500 |
    |---|---|---|
    | compiled | 42% | 56% |
    | rescaled | 73% | 86% |
    | soft:10 | 72% | 82% |
    | xavier | 75% | 75% |

    Almost all mutants repaired at 50 were also repaired at 500: 1 of 400 pairs was
    repaired only at 50, and 38 only at 500.
  - **Replay:** a smaller patience follows the same trajectory until it stops, so
    replaying the trainer's rule on the patience-500 curves gives patience 50–500 without
    new runs. Replaying 500 reproduces all 400 runs exactly. Replayed % repaired at
    patience 50/100/200/300/400/500:
    - compiled: 41/49/52/56/56/56
    - rescaled: 70/78/80/84/85/86
    - soft:10: 72/75/77/80/82/82
    - xavier: 75 throughout

    Compiled levels off at 300 and soft:10 at 400. Rescaled gains 2 more mutants from 300
    to 500, all on most_freq.
  - **Cost:** median epochs at 500 are compiled 2,153, rescaled 851, soft:10 1,211 and
    xavier 610. 12 of the 400 runs reached the 10,000-epoch cap (longest wall time 7.9 h):
    - 7 were still improving, mostly compiled-start reverse runs;
    - 2 had plateaued at low accuracy while tiny loss decreases kept resetting the counter;
    - 3 stopped early just under the cap, one of them repaired.
  - **Paper:** state patience 500, report the replay table in an appendix, and say that
    the comparison between starts doesn't depend on the patience setting. The v1 numbers
    (patience 50) understate every start except Xavier.
  - **Invalidates:** nothing frozen. All v2 GBPR runs use 500. The init pilot's
    first-round tables stay at 50 (`experiments/init_pilot`).

### F36 — Minibatches in a fixed order every epoch; compiled-init runs are deterministic — `fixed`
- **Evidence:** the v1 trainer (`experiments/train_mutations/trainer.py`, ported to
  `rasping/train.py`) slices `X_train[i:i+batch_size]` in order every epoch. The
  specification files are shuffled once when generated and never again. So a compiled-init
  run has no randomness at all: its "seed" changes nothing, and multiple seeds can't give
  uncertainty estimates (reviewers npsX and QMPc asked for them). Random-init runs vary only
  through their initialisation, so the two arms of the init comparison didn't share a source
  of variance.
- **Fix:** `Trainer(seed=...)` reshuffles the training set at the start of every epoch with
  its own NumPy stream (`default_rng([seed, 1])`, independent of the subsampling and
  re-initialisation streams). `rasping.repair` passes its `--seed`. There is no switch back
  to the fixed order: v2 runs all use the shuffled trainer.
- **Tests:** golden training entries re-recorded (compiled weights, encodings, accuracies and
  search entries unchanged); `tests/test_train.py` checks that the same seed reproduces a
  run and a different seed changes it.
- **Invalidates:** no reported number. The v1 results stay frozen. v2 training runs (main,
  spec size, init control and pilot) differ from v1 in batch order, so v1 and v2 numbers
  agree only statistically, not run by run.

### F8 — Spec-size ablation: N=40,000 point and baselines don't match the stated setup — `fixed`
- **Evidence:** `experiments/spec_size/launch_spec_size.py:8` runs N ∈ {100,…,25,000} with
  `N_STEPS=500k`; the N=40,000 column reuses the main runs, which have `n_epochs=10000`
  (≈1.56M step cap). The GP/BFS columns use the 500-program budget runs while the main
  experiments use 1,000.
- **Paper:** App. D says the gradient-step budget is fixed at 500k for all N.
- **Fix:** `experiments/spec_size/launch.py` includes N=40,000 under the 500k budget; the
  analysis uses the main 1,000-program baseline runs for v2 (v1 keeps 500 to reproduce).

## Symbolic baselines (GP / BFS)

### F3 — BFS is told the true mutation order — `fixed`
- **Evidence:** `experiments/gp_baseline/run_gp_exhaustive.py:330` sets
  `max_depth = mutation_order` of the mutant being repaired.
- **Paper:** not disclosed; this is oracle information on top of the operator oracle §5.3
  already acknowledges.
- **Fix (commit "Fix the symbolic baselines"):** BFS has no depth limit by default (budget only), decided
  Nov 24, 2026. `--max-depth` remains available.

### F5 — GP fitness uses train+val; paper says train — `fixed`
- **Evidence:** `experiments/gp_baseline/gp_core.py:375` (BFS likewise).
- **Fix (commit "Fix the symbolic baselines"):** GP and BFS fitness = training-split accuracy.

### F9 — Conflicting GP defaults; GP and BFS share an output dir — `fixed`
- **Evidence:** CLI defaults pop=16, k=3, budget=500 (`run_gp_baseline.py`) vs
  `run_gp_for_bug` defaults pop=60, k=4 (`gp_core.py:675-677`). Both runners default
  `--output-dir` to `experiments/gp_baseline/results` (`run_gp_baseline.py:120`,
  `run_gp_exhaustive.py:392`).
- **Fix (228d70d):** one set of defaults (`gp.DEFAULTS`, the paper's), output dirs
  `runs/symbolic_baselines/<method>_budget<B>/`.

### F17 — Baseline progress curves use the running maximum of the selected program's test accuracy — `fixed`
- **Evidence:** `best_test_acc` in the search histories is the test accuracy of the
  currently *selected* (best-fitness) program — not of any candidate, as first written
  here. But the curves (`plot_progress.py` `expand_gp_history_to_series`) and Table 8
  (`max_best_test_acc`) take its running maximum over time, so a mutant counts as repaired
  if the selection was ever ≥99% on test, even if later replaced.
- **Impact on v1:** none at the 99% threshold — running maximum and final selection give
  identical pass rates for every method, budget and mutation order (checked Nov 24, 2026).
- **Fix:** with F29 fixed the selected program's test accuracy is non-decreasing in
  fitness order only by chance, so v2 analysis should use the selected program's value at
  each step (`test_acc` of the final record for endpoints). See F4 for the GBPR side.

## Analysis and figures

### F4 — Fig 4/5 compare GBPR validation accuracy against baseline test accuracy — `fixed` (logging)
- **Evidence:** `experiments/gp_baseline/plot_progress.py:89-117` (with
  `# TODO: We need to store the test results`) uses `val_accs.npy` for GBPR. The §5.3 text then
  quotes the *test*-based rates (41.9% / 26.0% at orders 4 / 5, = Table 5) while the plotted
  GBPR plateaus are the validation-based 41.2% / 24.7%.
- **Fix (commit "Log the selected parameters' test accuracy"):** the Trainer records, at every
  validation step, the test accuracy of the parameters early stopping would return then
  (best validation loss so far): `selected_test_accs` in curves.npz / `selected_test_acc` in
  `val_curves.csv.gz`. `experiments/symbolic_baselines/analyze.py` uses it (and the baselines'
  selected-program test accuracy without running max, F17) when present; v1 tables still
  reproduce the submitted figures exactly.

### F16 — Fig 4 x-axis for GBPR is validation evaluations (every 10 epochs), not gradient steps — `fixed`
- **Evidence:** `plot_progress.py:120-147` indexes the per-job `val_accs.npy` series, which
  has one entry per 10 epochs (`VAL_STEP=10`). The caption says the x-axis counts gradient
  steps for GBPR.
- **Fix:** the axis is labelled for what it is (GBPR: evaluations every 10 epochs; GP/BFS:
  programs evaluated); the caption must say so. Fig 5 (time) is the comparable view.

### F18 — Fig 5 wall-clock time is estimated, not measured — `fixed` (logging)
- **Evidence:** GBPR time = (validation index) × `seconds_per_val_step` from
  `gbpr_timing.json`, a per-program average over a 10-job step-time benchmark
  (`train_mutations/benchmark_step_time.py`). GP/BFS time assumes a constant
  `duration_s / num_programs` per step (`plot_progress.py:168-190`).
- **Fix:** GBPR runs record per-epoch timestamps (`run.json` → `curves.csv.gz:time_s`, 228d70d);
  GP/BFS histories record `time_s` per evaluated program. The v2 analysis must use them.

### F10 — Repair threshold is defined inconsistently — `fixed`
- **Evidence:** `plot_progress.py:379` defaults `--threshold 1.0`;
  `analyze_test_results.py:822` uses `1 - linspace(0, 0.01, 5)`; `print_review_stats.py:30`
  and both dyck analyses hardcode 0.99; the LLM-patch evaluation used `== 1.0`.
- **Fix (228d70d):** `config.THRESHOLD` is the only definition.

### F11 — Maximum sequence length computed two ways — `fixed`
- **Evidence:** `gp_core.py:49` (max over train+val+test) vs
  `analyze_gp_bfs_dyck_balanced.py:~120` (test only); both include BOS, so candidates were
  built with max_len 11 while compiled models use 10.
- **Fix (commit "Fix the symbolic baselines"):** searches build candidates with `config.MAX_LEN`.

### F12 — Fig 1 / Fig 6 are not reproducible from the repository — `fixed`
- **Evidence:** `trajectory.pkl` is gitignored (`experiments/train_mutations/.gitignore`);
  the job IDs behind the two figures are not recorded. Three local pickles exist (reverse
  `231a32a5…`, `66056586…`; sort `92e80c60…`) and are preserved in the backup.
- **Fix (228d70d):** identified by parameter/checkpoint counts: Fig 1 = reverse
  `231a32a5efd24a10840857bd72e478a1`, Fig 6 = sort `92e80c60de964d53b02dc7e968a0559e`;
  recorded in `experiments/trajectories/{launch,plot}.py`; `launch.py` re-runs exactly these.

### F20 — Several paper table cells were computed by hand — `fixed`
- **Evidence:** Table 2 "Repaired (≥99%)" (random) and "Epochs to early stop" (buggy) are
  produced by no script; Table 6 "Majority" column is computed by neither dyck script;
  Tables 6, 7, 8, 9 are printed to stdout and transcribed.
- **Fix (228d70d):** every table is written as `.tex` by `experiments/*/analyze.py`
  (`scripts/reproduce_paper.py`); the Majority column is computed from the test splits.

## Code health

### F13 — `test_gp_core.py` fails — `fixed`
- **Evidence:** `experiments/gp_baseline/test_gp_core.py:35` hardcodes 14 mutation sites;
  there are 16.
- **Fix (228d70d):** `tests/test_baselines.py` asserts the per-operator counts (total 16).

### F14 — Stale docstrings and help texts — `fixed`
- **Evidence:** `--random-init` help in `train_mutations.py:208-210` still says "compile the
  ground-truth program"; `plot_spec_size.py:13-16` and `print_review_stats.py:7-13` say
  1,135/1,466 jobs while the code uses 847.
- **Fix (228d70d):** the scripts were rewritten (`rasping/repair.py`, `experiments/spec_size/`).

### F15 — `Model.train()` crashes — `fixed`
- **Evidence:** `src/model.py:432` passes `returnAllMetrics=` to `Trainer`, which has no such
  parameter (`src/trainer.py:25-48`). Affects only legacy code paths (to be deleted).
- **Fix (cd73c9a):** removed with the legacy code paths.

### F21 — Editable install points at a stale path; imports rely on `sys.path` hacks — `fixed`
- **Evidence:** the `.venv` editable finder maps packages to `/home/andre/Repos/RASPing/…`;
  22 files append to `sys.path`; `src/functions.py:13` and
  `experiments/mutation/load_mutations.py` import each other (the latter keeps a copy of
  `getAcceptedNamesAndInput` to dodge the cycle).
- **Fix (cd73c9a, 228d70d):** `rasping` package installed by `uv sync`; no `sys.path` hacks;
  scripts run from any directory.

### F22 — Unpinned core dependencies — `fixed`
- **Evidence:** `requirements.txt` pins `tracr` and `dm-haiku` to `@main`; `pyproject.toml`
  declares no dependencies; `uv.lock` contains only the project. The working `.venv` has
  tracr `9ce2b8c8`, haiku `47500fbd`.
- **Fix (cd73c9a):** all deps in `pyproject.toml`, git deps pinned to commits, transitive deps
  constrained to the v1 environment, real `uv.lock`.

### F23 — `jax_debug_nans=True` set globally on import — `fixed`
- **Evidence:** `src/model.py:14-16` changes global JAX config at import time (slows every
  computation and changes NaN behaviour for every importer).
- **Fix:** removed; the Trainer stops when the epoch loss is non-finite, restores the last
  finite parameters and records `diverged` in run.json. Golden tests unchanged.

## Found during the refactor (Nov 24, 2026)

### F24 — Specifications are not reproducible (unseeded RNG) — `fixed`
- **Evidence:** the random generators in `rasping/generators.py` draw from NumPy's global RNG
  and `scripts/generate_data.py` never seeds it, so `data/` cannot be regenerated.
- **Fix:** `data.generate(..., seed=)` and `generate_data.py --seed` (default 0). The committed
  v1 files of hist/most_freq/reverse/sort are kept as is (all v1 results use them); they
  cannot be byte-reproduced, only regenerated with the same distribution.

### F25 — `most_freq` exhaustive generator breaks ties differently — `fixed`
- **Evidence:** `generate_most_freq_exhaustive` sorts by `(-count, token)`; the random
  generator (used for `data/`) and Tracr's `make_sort_freq` keep first-occurrence order.
  Only the exhaustive generator (tests) is affected.
- **Fix:** stable sort by count, as Tracr; test updated.

### F26 — Training-time trajectory storage on every main run — `fixed`
- **Evidence:** v1 `launch_train_mutations.py` ran every mutant with `store_trajectory=True`
  (full parameter copy every 50 steps, kept in memory until the end). Long runs of large
  models (most_freq: up to 1.1M parameters) can exhaust memory. (It is *not* the cause of
  the missing results in F6.) `experiments/main_repair/launch.py` no longer stores
  trajectories.

### F27 — Table 8 bold entry contradicts its caption — `paper`
- **Evidence:** order 4, N=10k (18.4) is bold ("GBPR surpasses both GP and BFS") but BFS is
  20.6. `experiments/spec_size/analyze.py` bolds by the caption's rule.

### F28 — Dyck token recall ignores failed predictions — `obsolete` (F35)
- **Evidence:** `rasping/metrics.py::dyck_metrics` (v1 definition) counts a false negative only
  when the prediction is 0; positions where a GP/BFS program crashed (label −1) count as
  neither TP nor FN, inflating token recall / balanced accuracy for those programs (Table 6
  columns for baselines; Table 7 uses sequence-level metrics and is unaffected).
- **Fix:** failed predictions on positive tokens count as false negatives. The v1 tables in
  `results/v1_tmlr/dyck/` were computed with the old definition (frozen).

### F29 — Symbolic search breaks fitness ties with test accuracy — `fixed`
- **Evidence:** `rasping/baselines/gp.py:145,230`, `bfs.py:116`: among candidates with equal
  fitness the one with higher *test* accuracy is kept as best, so `best_source`/`test_acc`
  depend on the test set (separate from F17, which concerns the progress curves).
- **Fix (commit "Fix the symbolic baselines"):** ties keep the incumbent (first found); test accuracy is
  computed for reporting only.

### F30 — Compile/evaluation failures are silently scored 0 — `fixed`
- **Evidence:** `rasping/baselines/common.py:135-143` returns 0.0 on any error or timeout;
  `num_compile_failures` is therefore always 0 and broken candidates are recorded as `ok`.
- **Fix (commit "Fix the symbolic baselines"):** failures raise `CandidateError`; they are counted
  (`num_compile_failures`, `num_timeouts`), logged as `compile_fail` and excluded from the
  population/frontier. (On the golden mini-runs GP had 5 and 2 such failures.)

### F31 — Minor inconsistencies in the symbolic baselines — `fixed` (partly)
- GP status is `success_early` only if the perfect program is in the initial population;
  generation 2 never appears (double increment, `gp.py:171,196`); survivors are not
  tie-broken as the comment says (`gp.py:243`); GP mutations are not checked for no-ops
  while BFS drops them; BFS `duration_s` excludes data loading, GP's includes it;
  candidates are built with `max_len=11` (BOS counted) while compiled models use 10 (F11);
  duplicates in the initial population were counted twice.
- **Fix (commit "Fix the symbolic baselines"):** status `success_early` whenever a perfect-fitness program
  is found; consecutive generation numbers; `duration_s` excludes data loading for both;
  duplicates counted once. GP still does not filter no-op mutations (`wontfix`: part of the
  algorithm as published).
- The v1 spec-size baseline tables (budget 500) contain 1,691 GP / 1,760 BFS records — an
  older, larger mutant set; the analysis restricts them to the benchmark.

### F32 — GP/BFS fork worker processes after JAX is initialised — `fixed`
- **Evidence:** `evaluate_with_timeout` uses `multiprocessing` with the default fork start
  method; Python warns this can deadlock with JAX's threads.
- **Fix:** JAX is now imported only by the modules that use it (`model`, `losses`, `train`;
  lazily in `data.encode` / `metrics.exact_match_accuracy`), so the symbolic baselines
  never load JAX and forking is safe. Golden search results unchanged.

### F37 — A worker killed by the job's memory limit counts as a failed candidate — `fixed`
- **Evidence:** GP/BFS budget calibration on Berzelius (Nov 25, 2026). GP task 18464968_47
  (mutant `c3c77ba3afd54bbabe7fb5ec5fdb1f5d`, most_freq, order 5) ran under the 1-CPU
  default memory of 7,950 MB, because the launcher requested none. SLURM logged 8 oom_kill
  events (MaxRSS 7.27 GB), yet the job wrote a normal record (status `complete`, 1,147
  compile failures). `evaluate_with_timeout` (`rasping/baselines/common.py`) reported a worker
  that exited from SIGKILL as `CandidateError("error")`. GP and BFS then counted it in
  `num_compile_failures` and dropped the candidate, so 8 candidates were discarded because
  of the machine's memory, not because they were bad programs. The other 199 calibration
  jobs had no oom_kill events (largest MaxRSS 4.05 GB).
- **Fix:** a worker that dies from a signal raises `CandidateError("killed")`. GP and BFS
  count it in `num_killed` (in the record and in `records.run_row`), not in
  `num_compile_failures`; the search still drops the candidate, so trajectories are
  unchanged when nothing is killed. The baseline launcher requests `--mem-gb 32` by default.
  A record with `num_killed > 0` depends on the machine and should be rerun with more memory.
- **Rerun with 32 GB** (job 18466873): peak memory 18.5 GB, no kills. The 8 candidates ran
  into the 30 s evaluation timeout instead, so compile failures fell from 1,147 to 1,139 and
  timeouts rose from 31 to 39. The best program (test accuracy 0.2544) is unchanged. A
  killed candidate and a timed-out candidate are both dropped, so the search outcome didn't
  depend on memory here; only the failure counts did. The danger is the job itself being
  killed, or kills being counted as candidate failures.
- **Tests:** `tests/test_baselines.py::test_killed_worker_is_its_own_failure_kind`; golden
  search results unchanged.
- **Invalidates:** only the failure counts of the affected calibration record (replaced by the rerun).
  The v1 runs can't be checked (no SLURM accounting kept); v1 used the same default memory
  and budget 1,000, where the calibration's peak was lower.

### F38 — Mutations that cancel out leave an empty diff, which crashed the manifest build — `fixed`
- **Evidence:** first TracrBench manifest build on Berzelius (Nov 25, 2026). `build_manifest.py`
  failed with `CalledProcessError` from `patch` ("Only garbage was found in the patch input").
  8 of 50,250 cosmic-ray diffs were only the header `--- mutation diff ---`, with no hunks.
  All 8 were order-2 mutants whose two mutations undo each other at the same position (e.g.
  `ReplaceBinaryOperator_Sub_Mod` then `_Mod_Sub`), so the source is unchanged. The oracle
  labelled all 8 `CORRECT_MODEL`, so none could be selected.
- **Fix:** `apply_diff` returns the reference source for a diff with no hunk. The build
  also skips results of programs that aren't in `source/`, such as the duplicates removed by
  TracrBench rule 4, and prints a line for each.
- **Tests:** `tests/test_tracrbench.py::test_empty_diff_leaves_the_source_unchanged`.
- **Invalidates:** nothing. None of RaspBugs' 847 mutants has an empty diff or the reference
  source. A cancelling mutant is equivalent to the reference, and the oracle already excludes
  those. Cosmic-ray still spends an oracle run on each, and `tracrbench/mutants.csv.gz` lists them as
  order-2 `CORRECT_MODEL` mutants.

### F39 — GPU training is not reproducible run by run — `fixed`
- **Evidence:** the patience replay (F2) compared the replayed patience-50 outcome against
  the actual patience-50 runs (100 mutants × 4 starts, seed 0, same code, same start
  weights). Stopping epochs matched in 44/400 runs and test accuracies in 175/400.
  The repaired/not-repaired outcome flipped in 14/400:
  - 4 most_freq runs with test accuracy 0.975–0.992, on either side of the threshold;
  - 9 compiled-start sort/reverse runs whose trajectories ended differently.

  The validation-loss curves differ from epoch 0. Xavier runs were bit-identical after
  epoch 0 in 75/100 cases, while compiled runs differed by more than 1e-3 in 59/100: the
  compiled models' large weights amplify floating-point noise. All runs were on Berzelius
  A100 MIG slices (`gpu:0`).
- **Cause:** XLA's default GPU reductions are nondeterministic. This is the GPU analogue
  of F34.
- **Consequence:** totals per start agree within 3 mutants (compiled 41 vs 42, rescaled 70
  vs 73, soft:10 72 vs 72, xavier 75 vs 75), so aggregate comparisons hold. A single GPU
  run is not reproducible, and the noise is largest for compiled starts. v2 reports each
  mutant over 3 seeds (repaired in k of 3), which absorbs this along with seed variance.
- **Determinism test (Nov 26, 2026, jobs 18485069–78):** 10 pilot mutants were trained for
  300 epochs four times each on the same A100 MIG slice, alternating
  `XLA_FLAGS=--xla_gpu_deterministic_ops=true` with no flag. The mutants were 6 compiled
  starts whose outcome had flipped, 2 rescaled most_freq and 2 xavier.
  - With the flag, both runs were bit-identical in 10/10 (validation-loss curves and final
    parameters).
  - Without it, the runs differed in 10/10, from epoch 0 in 9 of them. Compiled starts are
    chaotic: two identical runs of d207dc97 ended at test accuracy 0.012 and 1.0, and of
    8606a012 at 0.74 and 0.011.
  - The flag costs 1.27× the time per epoch (median per mutant; range 1.15–1.46; shared
    node). It raised no XLA error.
- **Fix:** `rasping._jax_setup` adds `config.DETERMINISTIC_XLA_FLAG` to XLA_FLAGS before JAX
  starts, unless XLA_FLAGS already sets it. Every run records `xla_flags` in `run.json`.
  CPU runs and the golden tests are unaffected.
- **What it does and doesn't fix:** a v2 run is reproducible on the same hardware. The
  flag changes the arithmetic, so a deterministic run matches neither of the
  nondeterministic ones. It removes run-to-run noise but not the sensitivity: a compiled
  start's outcome still depends on tiny perturbations, now through the seed (batch order).
  That sensitivity is a result in itself, and the 3 seeds per mutant measure it.
- **Invalidates:** nothing frozen. The init pilot and patience-500 runs were made without
  the flag. Their aggregate comparisons hold, but they can't be reproduced run by run.

### F40 — Tracr-Injection's dyck program is wrong on long balanced words — `wontfix` (domain)
- **Evidence:** the Tracr-Injection reference `dyck` program (`tracr_injection/source/dyck.py`),
  compiled with its authors' settings (causal, max length 40, `mlp_exactness` 100), was checked
  on a 5,000-example test split of lengths 5-39 (Dec 8, 2026, before any mutant was generated).
  It answered 4,970 correctly. All 30 errors are balanced words of length 32-38 that it calls
  unbalanced; batched and one-at-a-time decoding agree. It is correct on every word of length
  31 or less in the split.
- **Decision:** the dyck specification uses the authors' training lengths, 5-30
  (`prepare_dyck_dataset(max_length=30)`), instead of their length-generalisation set capped at
  the compiled maximum (5-39). `config.TracrInjectionRules` records the domains; int_sum and
  count keep their largest sets, on which the references are correct.
- **Invalidates:** nothing (no mutant had been generated).

### F41 — The manifest build crashes on mutants whose program raises an unlisted error — `fixed`
- **Evidence:** first Tracr-Injection mutants (Dec 9, 2026). `build_manifest.label` stopped with
  "Unknown oracle output" on 8 int_sum mutants of orders 2-4. Each mutated
  `list(range(MAX_DIGITS))[::-1]` into `[::0]`, so building the program raised
  `ValueError: slice step cannot be zero` in the oracle's fixture (pytest "ERROR at setup of
  test_model"). The v1 rules only recognise SyntaxError, TypeError, AttributeError, IndexError and
  one AssertionError as a broken mutation.
- **Fix:** an output with an error while setting up `test_model` (building the mutated program) is
  `FAILED_MUTATION`. The rule is checked after all v1 rules, so it only labels outputs that used
  to crash the build. RaspBugs and TracrBench labels are unchanged.
- **Invalidates:** nothing.

### F42 — Sharded mutation runs oversubscribed their CPUs and lost all work at the time limit — `fixed`
- **Evidence:** Tracr-Injection mutation jobs (Dec 8-10, 2026). The int_sum order-5 job hit its
  24-hour SLURM limit; orders 1-4 had taken 2-2.7 hours. The cause was `cosmic-ray init`, not the
  shards (F45), but a killed sharded run would have lost its work: the shards ran in a temporary
  directory. Separately, `exec_sharded` gave each shard
  `os.cpu_count() // shards` BLAS/OpenMP threads. `os.cpu_count()` counts the node's 128 CPUs,
  not the job's 8, so 8 shards ran 16 threads each on 8 CPUs.
- **Fix:** threads per shard come from the job's CPUs (`os.sched_getaffinity`). Sharded orders
  work in `<root>/results/<program>/work_order=<k>/` and resume when started again: the sampled
  mutants and finished results are kept, and the sources are copied afresh. Tested by killing a
  3-shard TracrBench run after 3 of 23 mutants and resuming it: the labels are identical to an
  uninterrupted run. Unsharded runs (RaspBugs, TracrBench) are unchanged.
- **Invalidates:** the `TIMEOUT` labels of 28 mutants (dyck 19 of 952, int_sum 9 of
  800, orders 1-4). Their oracle hit the per-mutant limit (int_sum 30 min, dyck 1 hour); cosmic-ray
  records that as a `normal` run whose output is `timeout`. Oversubscription may have caused
  them. They were re-run with the corrected thread count and the same limits (job 18665185,
  Dec 10). 21 timed out again, so their label stands. 1 finished: int_sum order 4 `31174a81`,
  test accuracy 0.001, now `BUGGY_MODEL`. Its line in `tracr_int_sum_order=4.jsonl` was replaced,
  and the original is kept as `.jsonl.pre_rerun`. The other 6 (dyck, orders 1, 3 and 4) were
  killed when the job ran out of memory: 9 oracles shared 160 GB, with a peak of 167 GB. They were
  re-run one per process with 600 GB (job 18673123, Dec 11):
  - dyck order 1 `4c5394f6` is now `UNCOMPILABLE_MODEL`. Compiling it asks for a 268,324 × 268,324
    float64 matrix (536 GiB), and the oracle labels any compile error that way. Its line was
    replaced the same way.
  - dyck order 3 `c6a3f1c1` timed out again.
  - The other 4 (`1f3b8c4d`, `ca8b5f6b`, `a7160615`, `12f0eafd`) were OOM-killed again: together they
    used more than 600 GB, and one oracle alone reached 554 GB. They keep the `TIMEOUT` label. A
    model whose oracle needs that much memory cannot be repaired on an 80 GB GPU, so neither label
    could make them repair candidates.

  Final count: 26 of the 28 stay `TIMEOUT`, 1 is `BUGGY_MODEL`, 1 is `UNCOMPILABLE_MODEL`. int_sum
  order 5 ran after the fix, so its 3 timeouts are genuine.

### F43 — Tracr-Injection's count program is beyond our compute budget — `wontfix` (scope)
- **Evidence:** reference check (`make_specs.py --check`, Dec 9-10, 2026, one CPU node, job
  18658422). count compiles to 1,077,848,136 parameters in 7,009 s and takes another 6,674 s on
  the 5,000-example test split, peaking at 17 GB; it is correct on all 5,000. Each mutant costs
  the same in the oracle, about 24 core-hours, so up to 1,000 mutants (5 orders × 200) need
  about 24,000 core-hours. Only one of the eight `berzelius-cpu` nodes was in service, and it was
  shared. GPU nodes cancel jobs that leave their GPUs idle, which also rules out repair jobs that
  start with a 2-hour compile. Each repair would train a 1B-parameter model.
- **Decision:** count is removed from `config.TracrInjectionRules.programs` (Dec 10, 2026,
  before any count mutant was generated), with its source file and specifications. The
  benchmark is int_sum and dyck. The reference-check numbers above are its only count results.
- **Invalidates:** nothing.

### F44 — Repair evaluated whole splits at once, which does not fit Tracr-Injection's models — `fixed`
- **Evidence:** repair timing pilot (Dec 10, 2026). Repair computes accuracy, validation loss
  and start agreement on a whole split in one forward pass. That includes the training accuracy
  of all 40,000 examples every epoch. A dyck model (75M parameters) needs about 120 KB of
  activations per token, so the first test-split accuracy asked for 24.5 GB (out of memory on a
  10 GB MIG slice). On a full A100, the first training accuracy asked for 196 GB. int_sum
  (53M) ran out of memory on a MIG slice too.
- **Fix:** models with more than `config.LARGE_MODEL_PARAMS` (10M) parameters are evaluated in
  batches of `config.EVAL_BATCH` (256) examples, the training batch size. Accuracy and agreement
  are summed as counts, so they are exact. The validation loss is the size-weighted mean of the
  batch means, equal to the whole-split mean up to float rounding. RaspBugs and TracrBench models
  (at most 2.8M) still evaluate a whole split at once, so their numbers are unchanged (golden
  tests). `tests/test_tracr_injection.py::test_large_models_are_evaluated_in_batches` checks
  that batched and whole-split evaluation agree.
- **Invalidates:** nothing (no Tracr-Injection repair had run).

### F45 — cosmic-ray cannot sample int_sum's order-5 mutants in any time limit — `fixed`
- **Evidence:** the int_sum order-5 job ran `cosmic-ray init` for 24 hours (killed by SLURM), and
  again for 9.4 hours (cancelled) without finishing. For an order k > 1 with a mutation limit,
  the cosmic-ray fork reservoir-samples all k-combinations of mutations at distinct locations,
  walking through every one. int_sum has 524 mutations: 3.1e9 combinations at order 4 (orders 1-4
  took 2-2.7 hours per job), 3.2e11 at order 5, about 100 times more. dyck (179 mutations,
  1.4e9 at order 5) was fine.
- **Fix:** `raspbugs/sample_init.py` draws the same distribution by rejection: k distinct
  mutations uniformly at random, redrawn if two share a location or the combination repeats.
  The result is a uniform sample without replacement of the same set. `run_mutations.py` uses
  it only for orders with more than 1e10 combinations (`MAX_ENUMERATED`), so every order
  generated so far, and every RaspBugs and TracrBench order, used the fork's sampler. Its seed is
  `<program>:<order>`; the fork's sampler is unseeded. `tests/test_tracr_injection.py` checks
  the sample (distinct locations, no repeats, uniform). int_sum order 5 samples 200 mutants in
  seconds.
- **Invalidates:** nothing.

### F46 — A row with no scored target made the training loss NaN — `fixed`
- **Evidence (audit, Dec 20, 2026):** `cross_entropy_loss` averaged each row over its scored
  positions, `sum(ce * mask) / sum(mask)`. A row whose targets are all None (`data.UNSCORED`)
  divides 0 by 0, and the NaN spreads to the whole batch. InterpBench case_10 had 809 such rows
  in train (99 val, 96 test): nearly every batch of 256 holds one, so every case_10 run would
  have diverged in epoch 0 and been recorded as a failure (180 of the 3,672 queued runs, array
  18723671, held before any ran). Such rows also counted as exact matches, a free 1.9% of test
  accuracy. RaspBugs and TracrBench have no None targets; Tracr-Injection's specifications
  always score the answer positions, so no recorded run is affected.
- **Fix:** the denominator is `max(sum(mask), 1)`: such a row adds 0, and every other row is
  unchanged bit for bit (golden tests pass unchanged). The InterpBench import drops inputs whose
  outputs are all None (cases 10, 19 and 23; all three are excluded by F47 anyway).
  `tests/test_interpbench.py` checks both.
- **Invalidates:** nothing recorded. The queued InterpBench array is relaunched.

### F47 — InterpBench rule 3 scored None outputs that exact match ignores — `fixed`
- **Evidence (audit, Dec 20, 2026):** rule 3 (not trivial) compared whole output sequences,
  None included, while `Model.exact_match`, the oracle and repair don't score None targets.
  Scored as the model is scored, copying the input matches 100% of cases 10, 19, 21 and 23 (the
  first import recorded 0–2%), and one constant output matches 69% of case 12 and 57% of case
  32 (recorded 0%). All six are over the 50% limit. TracrBench's import has the same code, but
  none of its 77 specifications has a None target, so its records are right.
- **Fix:** `import_programs.matches` scores the constant and identity baselines like
  `exact_match`. The rules themselves are unchanged; they are now applied as written, before
  any InterpBench repair or baseline result exists. 24 of 37 cases are included (was 30). The
  manifest is the old one minus the 80 mutants of cases 10, 12, 21 and 32 (19 and 23 had none):
  328 mutants of 17 programs, every other selection unchanged. `tests/test_interpbench.py`
  recomputes both baselines from each test split.
- **Invalidates:** the 408-mutant InterpBench manifest of Dec 16, which no result used.

### F48 — Tracr-Injection is dropped from the paper — `decision`
- **Decision (Dec 16, 2026, after its repair results):** Tracr-Injection is not reported.
  The authors' reasons: it has only two programs (the third, count, was out of budget, F43),
  and doubts about its soundness. The known issues: the dyck reference is wrong outside a
  restricted domain (F40); dyck's compiled start already scores about 50% (median 0.52), the F35 trivial-predictor
  problem; and its repair design differs from the other benchmarks (20 mutants per program,
  one seed, a 1,000-epoch cap, which 47.5% of compiled runs hit). Its source repository has no
  licence, so its programs are not published here.
- **Results at the time of the decision** (120 runs, array 18679767, 1,148 GPU-h), repaired
  runs out of 20, at 99% / 100%: dyck compiled 19/0, rescaled 20/0, xavier 20/8; int_sum
  compiled 3/0, rescaled 0/0, xavier 20/0 (best 0.9984). On int_sum, rescaled does worse than
  compiled, unlike on every other benchmark.
- **Where it is:** the local branch `tracr-injection` (commits `487676019`, benchmark;
  `e6a4ea671`, `results/v2/tracr_injection_repair/`). The shared code it introduced stays: causal
  compilation, unscored targets, batched evaluation (F44), sampled mutation orders (F45); its
  tests are in `tests/test_infrastructure.py`. F40-F45 keep their Tracr-Injection evidence.
- **Invalidates:** nothing. If the paper mentions large programs, report these runs as a
  capped single-seed pilot rather than leave them out silently.
### F49 — v2 tables used the 0.99 threshold only, and their CIs ignored clustering by program — `fixed` (analysis)
- **Evidence (code audit, Dec 20, 2026):** `experiments/main_repair/analyze.py` `v2()` built
  every table and paired test at `config.THRESHOLD` = 0.99, and `analysis.mean_ci` resamples
  mutants. Recomputed from `results/v2` (per-run pass@1, %, at 0.99 / 1.0):

  | | compiled | xavier | rescaled | GP | BFS |
  |---|---|---|---|---|---|
  | RaspBugs | 50.7 / 31.8 | 66.8 / 57.6 | 86.4 / 46.6 | 55.3 / 55.3 | 71.4 / 71.4 |
  | TracrBench | 82.8 / 73.6 | 100.0 / 91.3 | 98.9 / 90.5 | 63.9 / 63.8 | 72.9 / 72.2 |

  - **The ranking depends on the threshold.** On RaspBugs, rescaled − BFS is +15.0 points
    at 0.99 and −24.9 at 1.0; rescaled − xavier is +19.6 at 0.99 and −11.0 at 1.0. On
    TracrBench, compiled − BFS is +9.9 [+6.9, +13.0] at 0.99 and +1.4 [−1.7, +4.6] at 1.0.
  - **The 0.99 allowance helps only GBPR.** GP and BFS stop at train fitness 1.0
    (`gp.py`, `bfs.py`): none of their records lies in [0.99, 1), against 1,013 rescaled,
    480 compiled and 234 xavier RaspBugs runs.
  - **Clustering.** RaspBugs has 4 programs, and most_freq is a third of its mutants. At 0.99,
    rescaled − xavier is +19.6 with a mutant-bootstrap CI of [+17.0, +22.3], but the
    program-cluster CI is [−6.7, +52.4] and only 1 of 4 programs favours rescaled (most_freq,
    where rescaled reaches 0.99 but almost never 1.0). Macro averages at 0.99: compiled 52.0,
    xavier 75.2, rescaled 85.6, GP 55.4, BFS 77.3. TracrBench (58 programs) is barely
    affected: its cluster CIs are two to three times as wide as the mutant ones, and pooled and
    macro rates agree within 0.2 points.
- **Fix:** `config.THRESHOLDS = (0.99, 1.0)`; `v2()` writes every table at both, tagged
  `_99` / `_100`. New in `rasping.analysis`: `cluster_bootstrap_means` / `cluster_ci`
  (two-stage: programs, then mutants within each drawn program; pooled or macro),
  `pass_at_1_summary` (pooled pass@1 with mutant and program CIs, and the macro average),
  `paired_difference_clustered`, and `check_complete`, which makes `v2()` fail unless
  every manifest mutant has every start × seed and one GP/BFS record (a missing run used to
  drop out of the denominator silently). New tables: `v2_summary_<t>`,
  `v2_pass1_per_program_<t>`, `v2_paired_clustered_<t>` (and `v2_tracrbench_*`), plus
  `v2_summary.csv`. `v2_pass1_by_program` is renamed `v2_pass1_by_group`.
- **Caveat:** with 4 programs, the RaspBugs cluster intervals are coarse (they can only take
  values from a few program combinations). They say that the RaspBugs comparisons do not
  generalise beyond these programs, not where the effect lies.
- **Tests:** `tests/test_analysis_v2.py` (`test_check_complete`,
  `test_cluster_bootstrap_widens_with_correlated_clusters`,
  `test_cluster_macro_weights_programs_equally`,
  `test_summary_and_clustered_paired_difference`).
- **Invalidates:** no results; the v2 paper tables and any claim stated at 0.99 only. The
  paper should report both thresholds, say that the symbolic baselines stop only at 1.0,
  and give per-program and macro results for RaspBugs.

### F50 — A program's compiled layout depended on what was compiled before it — `fixed`
- **Evidence (audit, Dec 20, 2026):** Tracr names an unnamed expression `<name>_<id>` from a
  global counter and orders the residual stream by label. Compiling RaspBugs mutant
  `9f9f689f` (hist) six times in one process: the third compile (label `hist_10` after
  `hist_6`) had different parameters, same shapes. A saved `model.npy` reloaded into such a
  compile scores 0.0 instead of 1.0, without any error.
- **Fix:** `rasping/model.py` starts the counter at 10^9, so every id has the same number of
  digits and labels sort in creation order, the same for every compile.
  `tests/test_controls.py` compiles that mutant six times. The golden tests pass unchanged.
- **Invalidates:** no reported number (each run trains and evaluates one in-process model).
  Post-hoc reloads of v2 `model.npy` files are unreliable: the residual order of a run is
  that of its process's compile history. The init pilot's `from:<job_id>` arm loaded
  another mutant's weights after a first compile, so its layout may not have matched.

### F51 — Training moves a correct compiled program away from correct, whatever the loss scale — `open`
- **Evidence (audit M3 and follow-up, Dec 20, 2026):** repair training (v2 settings) on the
  correct `sort` reference: test accuracy 1.000 -> 0.008 after one epoch. The audit blamed the
  loss scale (Tracr's fixed readout gives logits of about 1 vs 0, so a correct program's
  cross-entropy is about 1). Multiplying the logits by T = 30 makes its loss 7e-13 and its
  largest gradient 3e-9, yet accuracy still falls to 0.001: one Adam step at a batch loss of
  1.7e-9 took it from 1.000 to 0.003. Adam divides each gradient by its running magnitude,
  so every parameter with a gradient well above `eps` (1e-8) moves by about the learning rate,
  and the compiled weights are that sensitive. 2 epochs on 10,240 examples, test accuracy:

  | | eps 1e-8 (v2) | 1e-6 | 1e-4 | 1e-2 |
  |---|---|---|---|---|
  | sort, T = 1 (v2) | 0.077 | | 0.042 | |
  | sort, T = 30 | 0.001 | 1.000 | 1.000 | 1.000 |
  | hist, T = 1 (v2) | 0.996 | | 1.000 | |
  | hist, T = 30 | 1.000 | 0.980 | 0.952 | 1.000 |

  These cells are single runs (probably seed 42, the CLI default). Collapse depends on the batch
  order: at T = 30, eps 1e-8, sort stays at 1.000 with seeds 0 and 1 and falls to 0.003 with
  seed 42 (stage-0 review, CPU), and the hist row is not monotonic in eps. So the table
  shows that a larger eps makes collapse less likely, not that it is needed; the
  calibration measures survival rates over seeds.
- **Consequence:** the v2 compiled start is not a local refinement of the bug: the first
  epochs move it away from the program even where the program is right. This confounds the
  comparison of starts (compiled worst everywhere) and the claim that repair keeps the
  correct parts of a program.
- **Calibration (Dec 20, 2026; array 18787393, 480 runs):** the references of the tuning
  pilot's 8 TracrBench programs plus sort and hist, compiled start, 3 seeds, 100 epochs
  without early stopping. Runs (of 30) whose validation accuracy stays >= 0.99 at every
  check and at the end:

  | T \ eps | 1e-8 (v2) | 1e-6 | 1e-4 | 1e-2 |
  |---|---|---|---|---|
  | 1 (v2) | 11 | 13 | 14 | 11 |
  | 10 | 17 | 19 | 18 | 18 |
  | 30 | 19 | 26 | 25 | 29 |
  | 100 | 30 | 30 | 30 | 30 |

  Under the v2 settings, 19 of 30 runs of correct programs break (M3 holds beyond sort).
  The logit scale is what matters: at T = 100 every run stays correct at every eps,
  Adam's default included. At T = 30, eps 1e-6 (the provisional pilot setting) compute_median
  breaks with all 3 seeds. The tuning pilot's scaled configs use T = 100, eps 1e-8
  (`TuningPilot.on_level`, the design rule's pick).
- **Next:** `experiments/controls` (`config.ControlsDesign`, fixed before any control ran):
  the calibration arm trains correct reference programs at every (T, eps) pair over three
  seeds for a fixed 100 epochs, to find settings under which a correct program stays correct, without
  tuning on evaluation mutants; `reference_xavier` trains Xavier weights in each reference's
  architecture (M4). `repair --logit-scale/--adam-eps` default to the v2 values.

### F52 — Runs that reached the epoch cap returned their last parameters, not their best — `fixed`
- **Evidence (audit S2, Dec 20, 2026):** `Trainer.train` restored the best-validation
  parameters only after an early stop. A run that used all its epochs returned its last
  parameters and no `best_step`, although the docstrings say every run returns its best ones.
  In v2: 182 RaspBugs runs (131 compiled, 51 rescaled) and 27 TracrBench runs (all compiled)
  hit the 10,000-epoch cap; their reported test accuracy differs from that of their selected
  parameters by -0.015 / -0.012 on average, and one run flips at 99% (`e22b7479` compiled
  seed 0: 0.9782 reported, 0.9912 selected).
- **Fix:** at the cap the trainer restores the best-validation parameters and reports their
  step, as after an early stop. `tests/test_tuning.py` checks it. The golden tests pass
  unchanged.
- **Invalidates:** the test accuracy of those 209 capped v2 runs is that of their last
  parameters, which slightly disadvantages compiled and rescaled (the only starts that hit
  the cap). The v2 tables stay as recorded; the tuning protocol reruns capped runs it reuses.

### F53 — No record of how the returned parameters do on validation — `fixed`
- **Evidence:** runs recorded the test accuracy of their returned parameters, but their
  validation accuracy only at 10-epoch checks of the unrestored parameters
  (`final_val_acc` in collected tables is the last such check, not the returned weights).
  Tuning must select on validation only, so it needs the returned parameters' validation
  accuracy.
- **Fix:** `run.json` records `returned_val_acc` and `returned_val_errors`. Collected
  curves of runs that vary training settings are keyed by `logit_scale`, `adam_eps` and
  `learning_rate` too, so such runs of the same mutant don't collide.
- **Invalidates:** nothing.

### F54 — While the MIG node is down, small runs are packed several per A100, under MPS — `workaround`
- **Evidence:** node094, the only MIG node (`1g.10gb`), has been `inval` since about Dec 18,
  2026 ("gres/gpu count reported lower than configured (0 < 56)"). Berzelius may terminate a
  job whose average GPU power stays under 100 W after its first hour (MIG jobs are exempt).
  Benchmarks on an A100 80 GB, Xavier repairs, steady-state seconds per epoch per run (from
  `epoch_end_times_s`):

  | | MIG slice (v2) | A100, 1 run | A100, 8 runs | A100, 8 runs + MPS |
  |---|---|---|---|---|
  | increment_odd_indices `6fd4df98` | 0.76 | 0.36 (86 W) | 2.53 (117 W) | 0.70 (145 W) |
  | compute_median `c06d9197` | 5.49 | 0.61 (94 W) | | 1.98 (174 W) |

  (jobs 18785772, 18786581; power is the phase mean). Without MPS the GPU time-slices
  between processes: 8 runs give 1.15x the throughput of one. With MPS they give 4.2x
  (small model) and 2.5x (compute_median); per GPU that is 1.25x and 3.2x a full MIG node
  (7 slices). One run alone stays under 100 W. 8 compute_median runs peak at 37 GB.
- **Workaround:** `cluster.submit(pack=K)` (`--pack K` on the GPU launchers; refused by the
  CPU-only symbolic baselines) runs a queue of `2K` commands K at a time on one full A100,
  under a per-job MPS daemon, without JAX memory preallocation. It skips commands whose
  `run.json` exists, keeps each command's log in `submitit_logs/packed/`, and logs GPU
  power every 30 s to `submitit_logs/power/<job>.csv`. Launchers interleave programs so a
  queue mixes memory sizes and run lengths. Packing does not change what a run computes;
  runs are not bit-reproducible on GPU anyway (F39).
- **Limit (tuning, Dec 21, 2026; array 18800604):** 8 at a time does not fit every program on
  a 40 GB A100 (thin node). 22 of 1,044 runs died with `RESOURCE_EXHAUSTED`, all on programs
  with long sequences (swap_*, sum_with_next, sorting, set_to_median, element_divide,
  halve_second_half, sum_of_last_two), in 9 of 66 jobs. A failed run writes no `run.json`, so
  nothing wrong was recorded; they were rerun unchanged at 4 at a time (array 18802792).
- **Invalidates:** nothing.

### F55 — Early stopping on a scaled loss with an absolute threshold never saw an improvement — `fixed`
- **Evidence (stage-0 review, Dec 20, 2026, before any calibration or tuning run):** early
  stopping needs the validation loss to fall by `early_stopping_min_delta` = 1e-4 (absolute).
  With `--logit-scale` T >= 10 a correct program's scaled loss is about 1e-12, so no check
  counted as an improvement: `reference:hist`, T = 30, eps 1e-6, stopped at epoch 51 with the
  parameters of epoch 1 while its validation loss fell at every epoch. Runs at different T
  would have stopped, and chosen their returned parameters, by different rules.
- **Fix:** `repair` trains on the scaled loss but early stopping and parameter selection
  monitor the unscaled validation cross-entropy (`Trainer(val_loss_fn=...)`), so the rule
  is the same in every configuration; at T = 1 nothing changes. `val_losses` in
  `curves.npz` are unscaled. The calibration arm uses no early stopping (fixed 100 epochs).
- **Invalidates:** nothing (no scaled run had been made).

### F56 — Runs returned the lowest-loss parameters, not the most correct ones — `fixed`
- **Evidence (tuning pilot, Dec 21, 2026; array 18788842, 144 runs on 8 TracrBench tuning
  mutants):** a run returned the parameters with the lowest validation loss. 36 runs ended
  below 100% validation accuracy; 17 of them had reached 100% at an earlier 10-epoch check
  (4 of 11 at T = 1, 13 of 25 at T = 100). The repair criterion is exact match, and the
  loss can keep falling (sharper correct tokens) while a few sequences stay or turn wrong.
- **Fix:** `TrainConfig.selection = "val_errors"`: a run returns the parameters with the
  fewest wrong validation sequences, ties broken by the lower validation loss. Stopping is
  separate: training goes on while either the errors reach a new low or the loss improves
  as in v2 (by `min_delta` on its last improvement), so a run never stops earlier than under
  the v2 rule. A first version also stopped on errors first; the review found it returned
  the start's weights when errors rose before falling (element_second, T = 100: errors
  4,561 at epoch 0, about 5,000 until epoch 900, 0 at epoch 1,240). Replayed on the first
  pilot's 10-epoch checks, the final rule passes validation in 124 of 144 runs (v2 rule:
  108), losing none. It costs one validation pass per epoch. `--selection val_loss`
  restores the v1/v2 rule; `Trainer`'s default stays `val_loss`, so the v1 goldens hold.
  `tests/test_tuning.py` checks both.
- **Invalidates:** nothing recorded changes, but the v1 and v2 results used `val_loss` and
  so may undercount repairs (by how much is not measured; the pilot suggests mostly in
  runs that end just short of 100%). Runs from now on default to `val_errors`; `run.json`
  records `config.selection` (absent = `val_loss`). Launchers that resume a v2 experiment
  must pass `--selection val_loss` or the experiment would mix the two rules. The tuning pilot is rerun with it
  (`TuningPilot.stage = "pilot2"`).

### F57 — The scaled loss (T = 100) does not help once runs return their fewest-error parameters — `decision`
- **Evidence (pilot2, Dec 21, 2026; array 18792093, 144 runs, 18.5 GPU-h):** the pilot rerun with
  F56 selection. Of 8 tuning mutants per cell, returned parameters with 100% validation
  accuracy, per lr 3e-5 / 1e-4 / 3e-4:

  | start | T = 1 (eps 1e-8) | T = 100 (eps 1e-8) |
  |---|---|---|
  | compiled | 7 / 7 / 7 | 7 / 8 / 6 |
  | rescaled | 8 / 8 / 8 | 7 / 7 / 7 |
  | xavier | 7 / 8 / 8 | 6 / 6 / 7 |
  | all | 68 / 72 | 61 / 72 |

  T = 100 took ~5x the run time (72 vs 14 run-hours; median epochs 1,750-10,000 vs 540-680)
  and 19 of 24 xavier runs at T = 100 reached the 10k-epoch cap. No run with 100% validation
  accuracy was below 99% on test. The first pilot (`val_loss` selection) passed 108 of 144.
  F51 still holds (training moves a correct program), but with F56 selection a compiled start
  at T = 1 returns its correct parameters anyway (21 of 24), so the scaled loss is not needed
  to keep them. With 8 mutants, differences of 1-2 per cell are noise.
- **Decision:** the tuning (`config.TuningDesign`, registered in this commit, before any of its
  runs) tunes only the learning rate per start, at T = 1 and eps 1e-8: 116 tuning mutants x 3
  starts x 3 learning rates = 1,044 runs. Its choice rule is fixed in the docstring and in
  `tuning.choose_learning_rates` (validation only, `tests/test_tuning.py`).
- **Invalidates:** nothing. The pilots are exploratory and their mutants are tuning mutants.

### F58 — The tuning chose the largest learning rate for every start; the grid is extended — `deviation`
- **Evidence (tuning, Dec 21, 2026; arrays 18800604 and 18802792, 1,044 runs, 59 GPU-h):**
  tuning mutants (of 116) whose returned parameters get every validation sequence right,
  per lr 3e-5 / 1e-4 / 3e-4: compiled 84 / 91 / 101, rescaled 108 / 111 / 114, xavier
  113 / 116 / 116 (xavier's tie broken by median epochs, 525 vs 552). The registered rule
  (`TuningDesign`, F57) chose 3e-4 for every start: the grid's largest rate, so for compiled
  at least the best rate may lie above it.
- **Deviation:** the registration said the grid is not extended. After seeing this result
  (validation only; no evaluation run exists), we extend it by 1e-3 and 3e-3 for every start,
  and register an edge rule before running them: while any start's choice is the largest
  rate, add the next of 1e-2, 3e-2 for every start; stop when no choice is at the top or the
  extensions are used up (`TuningDesign` docstring, `tuning.next_extension`). The choice rule
  itself is unchanged. The lower edge is not extended: 3e-5 was below 1e-4 for every start.
- **Consequence:** the reported choice is made with knowledge of the first grid's validation
  results; the paper must say so. Evaluation mutants remain untouched.
- **Invalidates:** nothing (the 1,044 runs are reused unchanged).

### F59 — Benchmarks counted mutants with the same source as different mutants — `fixed` (rule)
- **Evidence (tuning soundness audit, Dec 22, 2026):** within one program, several manifest
  records had exactly the same source, reached by different mutation paths (e.g.
  `NumberReplacer` vs `decrement-integer`, or the same edits in another order): RaspBugs 42
  redundant records in 41 groups (reverse 22, most_freq 11, hist 6, sort 3), TracrBench 30
  in 29 groups (14 programs), InterpBench 6 in 6 groups (5 programs). Comparing sources up
  to names and comments (`programs.canonical_source`) finds the same groups. Five
  TracrBench evaluation mutants had the source of a tuning mutant, so tuning and evaluation
  were not disjoint.
- **Rule (decided Dec 22, 2026, by the user, before any tuned evaluation run):** within each
  program, mutants that are the same symbolic program are one mutant, and the pipeline
  dedupes before any selection or split. `raspbugs/build_manifest.py` (`distinct`, `select`)
  keeps, among a program's buggy representable mutants with one source, the lowest mutation
  order, then the smallest job_id, and only then draws the TracrBench/InterpBench 20 per
  program. Identical source in different programs is two mutants (different
  specifications); different source compiling to the same weights is two mutants (on the
  pre-F59 split, 99 TracrBench evaluation mutants with source different from every tuning
  mutant of their program compiled to the same weights and encodings as one; a symbolic
  repair must make different edits).
- **Rebuild:** TracrBench 1,153 -> 1,142 mutants (795 kept, 347 new, 358 left; apply_threshold
  18, multiply_by_length 19, next_prime 12 and replace_small_tokens 13 have no more distinct
  candidates); InterpBench 328 -> 326 (226 kept, 100 new; case_15 has 6); RaspBugs, which keeps
  every representable mutant, 847 -> 805 (its old manifest minus the 42). Rebuilt from the
  raw cosmic-ray outputs (`RASPing-tb/tracrbench/results`, `RASPing-ib/interpbench/results`);
  rebuilding the old rule from them reproduces the old manifests exactly. The old manifests
  stay, read-only, as `<name>_pre_f59.jsonl.gz`: `get` and `mutants(history=True)` find their
  records, so earlier runs, the v1 init control, the v2 init pilot and the tuning pilots
  (`tuning.pilot_mutants`) still resolve and reproduce. `architectures.csv` covers both
  (the 347 new TracrBench mutants compiled in job 18816924; old rows unchanged).
- **Consequences:** the tuning mutants are redrawn by the registered hash rule from the
  rebuilt TracrBench: 63 of 116 are unchanged, and 2 (bf34193f, 3469e118) have the source of a
  tuning mutant drawn before the rule (e142c9f1, c2294458), whose runs they reuse: a run
  depends on the mutant's source (compiled model), program (data), seed and settings, and the
  job id only names it (`rasping/repair.py`). Checked: each pair compiles to byte-identical
  parameters, and their 9 v2 runs each (3 starts x 3 seeds) agree on n_epochs, best_step,
  test and validation accuracy. `tuning.choose_learning_rates` counts such a run as the
  benchmark mutant's and refuses runs under both ids; the tuning launcher counts it as done.
  The other 51 tuning mutants are new: 765 runs (51 x 3 starts x 5 learning rates), then the
  registered choice and edge rule (F57, F58) are applied again to the 116. TracrBench
  evaluation (`tuning.evaluation_mutants`): the benchmark minus every mutant tuned on, i.e.
  with the program and source of a tuning mutant, of a tuning mutant drawn before the rule,
  or of a pilot mutant: 1,142 - 116 - 12 = 1,014. The 12 were tuned on before the redraw:
  0d42cd28, 1f902b13, 2f938d86, 331bd0a6, 37fdc767, 5673c3ff (a pilot mutant), 62833d97,
  7e55d881, a21cf64c, cc694b95, and a374802b and 4102f9e2 (same source as the first-draw
  tuning mutants b58ea7d3 and 5dfe1fa3, the latter a pilot mutant).
- **Shape twins:** `shape_twins` now returns benchmark mutants other than the mutant itself
  under another id. In the v2 init pilot (drawn before the rule; `history=True` reproduces
  it), 2 'from' twins had the mutant's own source, so those 'from' runs started from its
  own compiled weights: 360c0af1 -> 75b030f8 and a7ea0408 -> fc761d98.
  `results.mutant_table` lists benchmark mutants and pre-F59 records (`in_benchmark`,
  `duplicate_of`); v2 analyses keep benchmark mutants only. New samples
  (`stratified_sample`) draw from the benchmark; `history=True` reproduces old ones.
- **Invalidates:** the tuning choice of F58 (redone on the redrawn tuning mutants) and every
  v2 TracrBench/InterpBench count or rate built before this entry (different mutants);
  v2 RaspBugs tables (42 duplicates weighted some programs and mutation paths twice). No
  run is wrong; runs of mutants that left a benchmark are no longer reported.
  `results/v1_tmlr` is frozen and unaffected (its own mutant table).

### F60 — The GP baseline ran with untuned v1 settings while GBPR is tuned — `fixed` (design)
- **Evidence (tuning soundness audit, Dec 22, 2026):** GBPR's starts each get a learning rate
  chosen on the 116 tuning mutants (F57, F58), but GP ran with the v1 population 16 and
  tournament 3, never tuned on any mutant, so a GBPR-vs-GP comparison would favour GBPR.
- **Design (decided Dec 22, 2026, by the user; registered before any run,
  `config.GPTuningDesign`):** GP is tuned on the same 116 tuning mutants: population size
  (8, 16, 32, 64, 128) x tournament size (2, 3, 5), budget 5,000 programs, seed 0, one run
  each (1,740 CPU runs, `experiments/gp_tuning/`). GP never sees the validation split, so
  each run records `val_acc`, the validation accuracy of the program it returns
  (`experiments/symbolic_baselines/run.py`, after the search). Choice (validation only):
  most `val_acc == 1`, then most `val_acc >= 0.99`, then the lowest median programs
  generated, then the v1 setting, then the smallest population and tournament
  (`tuning.choose_gp`); a validation evaluation that was killed or timed out is rerun, and
  a run with no program counts as not repaired. Edges, one per round: a choice at the
  smallest population adds 4, else one at the largest tournament adds 8
  (`tuning.next_gp_extension`). 128 is the upper population edge: generation 0 tries up to
  20 x population mutants of the mutant (2,560 of 5,000 programs at 128), so larger
  populations could spend the budget before evolving on mutants with few neighbours.
- **Amendment (Dec 23, 2026, decided by the user before the choice was seen):** one tuning
  mutant (b0345fdd, increment_to_multiple_of_three, `3 ** (x + 4)`) had candidate
  evaluations OOM-killed in 13 of its 15 runs at 32 GB; rerun at 128 GB (array 18827077),
  8 still had kills (peak RSS 128 GB), since its mutations build ever larger powers. A
  candidate killed at `GPTuningDesign.kill_limit_gb` (128) now counts as unbuildable, like
  one over the timeout; below it the run is still rerun. `run.py` records the job's memory
  limit (`mem_limit_gb`); the 13 rerun records were given 128 by hand (sacct of 18827077:
  ReqMem 128G), their 32 GB first runs are kept in `runs/gp_tuning/killed_32gb/`.
- **Result (Dec 23, 2026; `results/v2/gp_tuning/runs.csv`):** population 128, tournament 2:
  101/116 tuning mutants with validation accuracy 1 (128/5 also 101, more programs; 128/3
  100), against 73 for the v1 setting (16, 3) and 64-66 at population 8. Repair rises with
  the population across the whole grid and the choice sits at its registered upper edge
  (128; no extension above it, see edges), so GP might do better still with larger
  populations: report it as at the edge. For comparison, GBPR on the same 116: compiled
  101, rescaled 116, xavier 116 (F61). Validation and test agree on every row.
- **Review (before launch):** `run.py` crashed on a GP `failed_to_initialize` result (no
  `best_source`) and wrote no record; it now writes the record with `val_error`
  "no_program". The launcher defaults to the CPU partition. The
  evaluation runs GP with the chosen setting on the same evaluation mutants as GBPR.
- **Invalidates:** nothing yet; GBPR-vs-GP comparisons built on the untuned v2 GP runs.

### F61 — Tuned evaluation: the choice after F59, and the evaluation design — `decision`
- **Tuning result (Dec 23, 2026; the 1,740 runs the choice counts, of the 2,505 of stage "full" in
  `results/v2/tuning/runs.csv`, which include the 51 first-draw mutants replaced in F59):** on
  the redrawn 116 tuning mutants (F59) the registered choice (F57, F58) gives compiled 3e-4
  (101/116 with 0 validation errors), rescaled **3e-4** (116/116; it was 1e-3 with 114 before
  the redraw, and 1e-3 still has 114) and xavier 1e-3 (116/116, fewest median epochs among
  the three rates at 116). No start chose the largest rate (3e-3), so the edge rule ends the
  search. Rescaled and xavier are on a plateau: 3e-4 to 1e-3 reach 114-116 for both.
- **Evaluation design (decided Dec 23, 2026 by the user, before any evaluation run;
  `config.EvaluationDesign`, `experiments/evaluation/`):** each start at its chosen rate,
  selection `val_errors`, T = 1, eps 1e-8, on `tuning.evaluation_mutants`: TracrBench 1,014,
  RaspBugs 805, InterpBench 326; seeds 1, 2, 3, the user's choice, a `deviation` from the
  `V2_SEEDS` (0, 1, 2) that F57 registered (the evaluation mutants share no source with a
  tuning mutant, so either set is sound); 19,305 runs in `runs/evaluation_<benchmark>/`.
  GP repairs the same mutants at the same seeds with its tuned setting (F60). Packed jobs
  spread programs in proportion to their size, so heavy programs do not fill one GPU (F54).
- **Exposure to report:** 92 of the 805 RaspBugs evaluation mutants were in the init pilot,
  which chose the starts and the patience (F2); RaspBugs is reported with and without them.
- **GP evaluation (Dec 23, 2026):** GP at the tuned population 128, tournament 2
  (`EvaluationDesign.gp_setting`, pinned by a test against `results/v2/gp_tuning/runs.csv`)
  on the same evaluation mutants at seeds 1-3, budget 5,000, one CPU job per run
  (`experiments/gp_evaluation/`; TracrBench: 3,042 runs, ~1,200 CPU-h). Runs with a worker
  killed below 128 GB are rerun with `--rerun-killed --mem-gb 128` (F60 memory rule).
- **Analysis:** `experiments/evaluation/analyze.py` checks every evaluation mutant x start x
  seed, writes the main tables under `eval_<benchmark>_`, and (context only) compares each
  start with its untuned v2 runs on the mutants that have both. Tuned GP joins once its
  evaluation runs.
- **Invalidates:** nothing; the untuned v2 main runs (lr 1e-4 for every start, seeds 0-2)
  become the pre-tuning results.
- **Running notes (Dec 24-25, 2026):**
  - GBPR runs that ran out of GPU memory at pack 8 were rerun at pack 4 (F54): 5 on
    TracrBench (`swap_min_max`, `swap_odd_index`), 29 on RaspBugs, none on InterpBench.
  - GP memory kills at 32 GB were rerun at 128 GB: 12 on TracrBench (all
    `increment_to_multiple_of_three`, 7 killed again at 128 GB and kept under the rule), 1 on
    RaspBugs (`sort`), 2 on InterpBench (`case_22`).
  - Kill count vs Slurm: every GP job Slurm marked FAILED has a record with `num_killed > 0`,
    except one InterpBench rerun at 128 GB (`case_22`, job 1e511261, seed 1, array
    18873391_0). Slurm reported an `oom_kill` event, but the record has `num_killed = 0`,
    `status = success_early` and test 1.0. `evaluate_with_timeout` counts a kill only when the
    worker's exit code is a signal and the result queue is empty. A worker killed after it
    queued its result, or one killed while it was being terminated for a timeout, is counted
    as a success or as a timeout instead. At 128 GB a killed candidate counts as unbuildable
    anyway, so the outcome is unchanged; the record stands. `open`.
  - The printed tuned-vs-untuned table rounded threshold 0.99 to "1.0"; the CSV was right.
    Fixed (per-column format).

### F62 — InterpBench case_14: a test output that never occurs in training — `open` (found after the evaluation)
- **Evidence (Dec 25, 2026, from the tuned evaluation):** every GBPR run on case_14 (count
  of 'a') reaches at most 2,951/2,952 on test (0.9997), at every start and seed, so its
  pass@1 at 1.0 is 0 for all three starts. At 0.99, xavier is 100. GP, which runs the program
  symbolically, has 100. The test split has one input with nine 'a's (output 9). No training
  example has output 9: the training counts go up to 8. A trained model has never been shown
  that output. Rule 2 (the compiled correct program matches `rasp.evaluate` on every test
  example) holds, so the benchmark rules did not catch it.
- **Scan of all three benchmarks:** case_14 is the only program with a test output value that
  is missing from training. TracrBench `element_divide` and InterpBench `case_09` each have
  one test example with a value that occurs in training, but never at that position.
  Neither caps repair: both programs reach 98-100 at 1.0.
- **Consequence:** at threshold 1.0, InterpBench GBPR loses case_14's 20 mutants (6.1 points of
  pass@1, 1/17 of the macro average) for a reason unrelated to repair. The rules were fixed
  before the results, so case_14 stays in the benchmark. Whether to report a sensitivity
  analysis without it is the user's decision.

### F63 — Noise pilot: a start between rescaled and xavier — `exploratory` (design, Dec 26, 2026)
- **Motivation (from the evaluation, F61):** where xavier falls short at 1.0, rescaled often
  does not, and the reverse. Rescaled wins on `rank`, `zero_if_less_than_previous`,
  `interleave_reverse`, `mirror_first_half`, `case_06`, `case_25`. Xavier wins on
  `compute_median`, `set_to_median`, `sorting`, `case_09`. Rescaled is deterministic, so its
  seeds differ only in data order. The user proposed adding noise to the compiled start
  besides rescaling it.
- **Start `mixed:<a>`** (`Model.set_mixed_weights`): each >=2-D tensor is
  sqrt(1-a) * rescaled + sqrt(a) * a Xavier draw, biases zero. a=0 is rescaled exactly; a=1 is
  the xavier start exactly (same seed). Non-zero tensors stay at Xavier scale. Tensors that
  compile to all zeros (unused layers; e.g. 10 in a swap_first_last mutant) get only the
  noise, at sqrt(a) times Xavier scale. So a sets both the structure-to-noise ratio and how
  much the unused layers start switched on.
- **Design (`config.NoisePilot`, fixed before any run):** a = 0.25, 0.5, 0.75 at both tuned
  rates (3e-4, 1e-3), against rescaled and xavier at both rates: the tuned rescaled@3e-4
  and xavier@1e-3, plus rescaled@1e-3 and xavier@3e-4 as controls, so the rate is not
  confounded with the start. Seeds 1-3, on 125 development mutants: 10 arms, 3,750 runs,
  about 160-250 GPU-h.
- **Development mutants:**
  - Fresh candidates, never run: buggy, representable and distinct (F59), and not selected
    for any benchmark.
  - None shares a duplicate group with a record of the current or pre-F59 manifests.
  - They come from the 25 programs where tuned rescaled or xavier had pass@1 < 95% at 1.0 in
    the evaluation: 19 TracrBench, 6 InterpBench (case_14 is left out, F62).
  - 5 per program, one per order, stratified, seed 0.
  - `experiments/noise_pilot/build_devset.py` writes them to `<benchmark>_dev.jsonl.gz`.
    `Benchmark.get` reads them; `mutants()` and `mutant_table` never list them.
- **Rule:** a mixed arm that beats all four references at 1.0 gets its own pre-registered
  full evaluation. Each comparison needs its program-clustered 95% CI (`cl_lo`) above zero.
  The clusters are balanced (5 per program), so this equals the macro CI.
- **Status:** the programs were chosen from evaluation results, so this is development. A
  positive result is a hypothesis, not a claim. The six mixed arms are read without a
  multiplicity correction.
- **Review fixes (before launch):** the zero-tensor scale is now documented; the
  rescaled@1e-3 and xavier@3e-4 controls were added; `Benchmark.duplicate_of` returns None
  for development ids (it raised KeyError, although `in` now finds them).

- **Result (Dec 27, 2026; `results/v2/noise_pilot/`, `noise_pilot_*.csv`):** every run
  finished. At 8 per GPU, 18 packed jobs failed on GPU memory and 2 on the CUDA start-up
  failure (F54); their 35 unfinished runs were rerun at 4 per GPU. Pass@1 at 1.0, with lr 3e-4 / 1e-3:
  - rescaled 78.1 / 80.0; xavier 81.3 / 82.7;
  - mixed:0.25 86.7 / 89.6; mixed:0.5 80.8 / 88.8; mixed:0.75 87.7 / 90.7.

  At 0.99 every mixed arm and both xavier arms are at 100. **The rule is not met.** The best
  arm, mixed:0.75@1e-3, beats three references with `cl_lo` > 0, but against rescaled@1e-3
  its `cl_lo` is 0.0 (-0.000). Every other arm's worst `cl_lo` is between -1.1 and -10.9.
  The gain at 1e-3 is consistent across alphas (+6 to +8 points over xavier@1e-3). Per
  program, mixed matches xavier where rescaled fails (compute_median, set_to_median, case_09)
  and rescaled where xavier fails (count_less_than). The user decided a proper follow-up
  anyway (F64).

### F64 — Noisy starts: tuned per alpha, then evaluated; rule false, reported as a sweep — `decision` (design, Dec 28, 2026; amended Jan 1, 2027)
- **Why:** the pilot (F63) found a consistent gain for `mixed:<a>` at lr 1e-3, but narrowly
  missed its rule. Its rates were compared on development mutants at two rates only. The
  references' rates came from the pre-registered tuning (F57, F58), so the noisy starts get
  the same protocol before any evaluation (the user's call).
- **Tuning (`config.NOISE_TUNING`, fixed before any run):** `TuningDesign` with only the starts
  (`mixed:0.25`, `mixed:0.5`, `mixed:0.75`) and the stage changed. The rest is unchanged:
  - the 116 TracrBench tuning mutants at seed 0;
  - grid 3e-5 to 3e-3, plus the edge rule (F58);
  - the validation-only choice (`tuning.choose_learning_rates`).

  1,740 runs in `runs/noise_tuning/` (`experiments/noise_tuning/`), about 80 GPU-h.
- **Evaluation (`config.NoiseEvaluationDesign`, fixed before any run):**
  - each alpha at its tuned rate, copied into `learning_rates` once the search is done; the
    launcher refuses until then;
  - the tuned evaluation's mutants, seeds 1-3, and settings;
  - references: that evaluation's runs of the same mutants and seeds (compiled, rescaled,
    xavier, GP);
  - InterpBench first (~150 GPU-h), then RaspBugs whatever InterpBench shows (~1,200 GPU-h;
    the user's decision, before any run). TracrBench is not planned (xavier is at 97.7%
    there). Both are reported.
- **Rule:** every alpha is reported; none is picked on evaluation results. At 1.0, all six
  comparisons (each mixed start minus rescaled and minus xavier) must pass. Requiring all
  of them needs no multiplicity correction.
  - **RaspBugs (confirmatory; the pilot never touched it):** mutant-level `ci_lo` > 0 and
    no program favouring the reference. With 4 programs a program-clustered percentile CI
    runs at about 6% one-sided, not 2.5% (review), so it is reported, not used.
  - **InterpBench (secondary):** program-clustered `cl_lo` > 0.
  - The headline claim "noise helps" needs RaspBugs to pass.
- **InterpBench caveat (review, confirmed):** its room to improve is all in the six pilot
  programs; case_14 is at 0 for every start (F62), and both references are at 100 on the
  other 10. Those programs were picked because these same reference runs (seeds 1-3) fell
  short on them (F63). The references are reused rather than rerun at fresh seeds (the
  user's decision), so regression to the mean favours the mixed starts there.
- **Review fixes (before launch):**
  - amendment review (Jan 1): `noise_evaluation_tracrbench` added to `REPAIR_EXPERIMENTS`
    (collect would have refused it), with a test over every benchmark; the TracrBench
    caveat and the pilot/other split above; two numbers corrected;
  - the F63 result's insertion had deleted the F33 heading; restored;
  - `noise_tuning/analyze.py` read every reference tuning stage and would raise; it now
    filters to stage `full` and prints that context after the decision;
  - the tuning launcher now interleaves programs (F54: heavy programs no longer share a
    packed job);
  - the protocol test allows the F58 extension rates.
- **Tuning result (Dec 29, 2026; `results/v2/noise_tuning/`, `noise_tuning_choice.tex`):** all
  1,740 runs finished with no failures. Every alpha chose lr 1e-3 (inside the grid; search
  done), the same rate as xavier. The search was near ceiling, as it was for the references:
  - at 1e-3 all three alphas get every validation sequence right on all 116 mutants;
  - mixed:0.25 and mixed:0.5 tie at 116 with other rates (0.25 with 1e-4 and 3e-4; 0.5 with
    3e-4), so the fewest-epochs tiebreak picked 1e-3;
  - mixed:0.75 reaches 116 only at 1e-3.

  Test pass at 1.0 (reported, not used): 112, 114, 113 of 116, against rescaled 110 and
  xavier 114.

- **InterpBench result (Jan 1, 2027; `results/v2/noise_evaluation_interpbench/`, 2,934 runs,
  none failed):** rule (secondary) **False**. pass@1 at 1.0: compiled 56.3, rescaled 76.7,
  xavier 80.7, mixed:0.25 88.0, mixed:0.5 85.6, mixed:0.75 84.8, GP 85.0. Minus xavier:
  +7.4, +4.9, +4.1 (mutant `ci_lo` 4.7, 2.2, 1.8; program-clustered `cl_lo` -0.1, -2.1,
  -0.6). At 0.99 every mixed start is at 100, as xavier is. The caveat above applies.
- **RaspBugs result (Jan 1, 2027; `results/v2/noise_evaluation_raspbugs/`, 7,245 runs, none
  failed):** rule (confirmatory) **False**, so the headline claim "noise helps" is not
  supported. pass@1 at 1.0: compiled 41.6, rescaled 59.1, xavier 67.0, mixed:0.25 87.4,
  mixed:0.5 76.9, mixed:0.75 67.1, GP 76.3.
  - Every alpha beats rescaled (mutant `ci_lo` > 0, all 4 programs in favour).
  - Against xavier: +20.4, +9.9, +0.1 (`ci_lo` 17.7, 8.0, -0.9). xavier is ahead on 2
    programs for every alpha (reverse by 1.1, 0.3, 0.5 points; sort by 3.1, 5.2, 2.9), which
    fails the no-program-against condition.
  - The gain is most_freq (273 of the 805 mutants): rescaled 2, xavier 6, mixed 70, 40, 10
    (GP 80). It carries 22.7 of mixed:0.25's +28.3 over rescaled, and more than all of its
    +20.4 over xavier (21.4); without most_freq, xavier is highest (98.1 vs 96.1-96.6, QA
    audit). Here the smallest alpha is best, unlike the pilot, where 0.75 was.
  - Without the 92 init-pilot mutants (the F61 sensitivity): compiled 40.8, rescaled 58.2,
    xavier 66.2, mixed 87.0/75.8/66.3, the same picture (QA audit, recomputed from
    runs.csv).
- **Amendment (Jan 1, 2027, after both results; the user's decision):** the paper reports
  every alpha as a sweep from the compiled structure to random, not as a test that noise
  helps:
  - scale: compiled -> rescaled (same structure, Xavier scale);
  - structure vs randomness: rescaled (alpha 0) -> mixed:0.25, 0.5, 0.75 -> xavier (alpha 1,
    the same seed and noise draw), at a fixed scale.

  The sweep is descriptive: no rule, and no alpha is picked. TracrBench is added
  (`NoiseEvaluationDesign.descriptive`) so the sweep covers all three benchmarks, with the
  same starts, rates, seeds and settings: 1,014 evaluation mutants x 3 alphas x 3 seeds =
  9,126 runs, about 415 GPU-h as its reference run. Its evaluation mutants are disjoint from
  the 116 tuning mutants and from the pilot's development mutants, so the noisy starts have
  never run on them. The two registered rules stay as they were, and their outcome (False on
  both) is reported.
  - **TracrBench caveat (review, confirmed):** the InterpBench caveat applies here too. 19 of
    its 58 evaluation programs are the F63 pilot programs, chosen because these same
    reference runs (seeds 1-3, reused) had pass@1 below 95% at 1.0. Every other program is
    at 95 or above on both references, so all its room to improve is in pilot-selected
    programs, and regression to the mean favours the mixed starts there. The analysis
    therefore also reports every arm over the pilot programs and over the rest
    (`noise_eval_<benchmark>_by_pilot.csv`, all three benchmarks; RaspBugs has none).
  - **Readout (the user's decision, Jan 1):** each benchmark is read pooled over all its
    programs (`noise_eval_<benchmark>_summary.csv`). The pilot looked first at the programs
    with room to improve, but the paper treats each benchmark as a whole. The pilot/other
    split is supplementary; it shows where the gain comes from and backs the caveat. On
    InterpBench, all of the gain is in the pilot programs (pass@1 at 1.0: rescaled 53,
    xavier 64, mixed 84/79/76); on the other 206 mutants rescaled, xavier and every mixed
    start are at about 90 (compiled 70, GP 91).
- **Tuned rates differ (the whole sweep; for the record):** each point uses its own tuned rate
  (rescaled 3e-4; every alpha and xavier 1e-3), all chosen by the same tuning procedure, so
  each start is compared at its best setting (the user, Jan 2: not a soundness issue; the paper
  text mentions it). The rescaled -> mixed:0.25 step also changes the rate. The pilot (F63) gives
  only a partial check: at the same rate (1e-3), the mixed starts were 8.8-10.7 points above
  rescaled (mutant CI above zero, program-clustered CI touching zero), while rescaled gained
  only 1.9 points from 3e-4 to 1e-3.
- **TracrBench result (Jan 1, 2027; `results/v2/noise_evaluation_tracrbench/`, 9,126 runs;
  descriptive, no rule):** one packed job was cancelled by the account's GPU run-minutes
  limit (`AssocGrpGRESRunMinutes`); its 12 runs were rerun at `--pack 4`, so none are
  missing. About 256 GPU-h. pass@1 at 1.0, pooled: compiled 81.0, rescaled 95.2, xavier 97.7,
  mixed:0.25 96.7, mixed:0.5 96.6, mixed:0.75 96.8, GP 81.7. At 0.99 every mixed start is at
  100, as xavier is (rescaled 99.7).
  - Every alpha is between the two ends: above rescaled by 1.3-1.5 (mutant `ci_lo` > 0) and
    below xavier by 1.0-1.2 (mutant `ci_hi` < 0, program-clustered CI across zero). The curve
    is flat in alpha. The gain over rescaled comes from a few order-statistic programs
    (compute_median, set_to_median, sorting); by program, rescaled is ahead on 13, 15, 17
    against 13, 11, 12 for alpha 0.25, 0.5, 0.75.
  - Per program, the mixed starts recover most of the better end, whichever end that is.
    Where rescaled beats xavier, they land near rescaled (rank: rescaled 100, xavier 80,
    mixed:0.25 94; zero_if_less_than_previous 100 / 87 / 98). Where xavier beats rescaled,
    they land near xavier (compute_median 41 / 100 / 87; sorting 54 / 100 / 83). But 4-7
    programs per alpha fall more than 5 points below both ends (e.g. sum_with_next
    94 / 94 / 70).
  - Pilot programs vs the rest: rescaled 86.7 / 99.6, xavier 93.5 / 99.9, mixed 91.4-91.9 /
    99.2-99.4.
- **Across benchmarks:** where both ends are low, the mixed starts can beat both (RaspBugs
  most_freq: rescaled 2, xavier 6, alpha 0.25 70; InterpBench case_22: 7 / 43 / 65-85;
  case_17: 30 / 48 / 67, 48, 60, so alpha 0.5 only ties xavier). Both InterpBench programs
  are pilot-selected, so the regression-to-the-mean caveat applies to them (QA audit, Jan 2).
- **Presentation (Jan 2, 2027; the user's decision, option A):** the sweep is a main-text
  result, and every alpha is a row of the headline table and figure (`eval_main_<t>.tex`,
  `eval_pass1_<t>.pdf`, rows in sweep order: compiled, rescaled, alpha 0.25 / 0.5 / 0.75, Xavier,
  GP), with no row highlighted. Making alpha 0.25 "the method" was considered and set aside:
  it would be a pick on evaluation results (tuning ties every alpha at 116/116), the
  registered rule is False, its RaspBugs gain is mostly most_freq, and it trails Xavier on
  TracrBench (96.7 vs 97.7). The text may say alpha 0.25 has the highest pass@1 on RaspBugs
  and InterpBench, as a description.
- **Fresh-seed references not pursued (the user's decision, Jan 1):** rerunning the InterpBench
  references at new seeds, to remove the regression-to-the-mean caveat, is set aside. The same
  holds for TracrBench, whose references are reused in the same way. No alpha
  or rate was picked on those programs; the pilot only checked whether mixing the starts works
  at all. The caveat stays in the text.
- **Figure (Jan 1): `paper_artifacts/v2/figures/noise_sweep_{100,99}.pdf`**, from
  `experiments/noise_evaluation/plot.py --version v2` (reads the three `_summary.csv`). It shows
  pass@1 against alpha per benchmark, with compiled and GP as reference lines. A QA audit
  (five lenses, each verified) changed:
  - the x-axis label, from "share of variance drawn at random" to the formula. Tensors that
    compile to all zeros get only the noise term, so alpha also sets how strongly unused
    layers start switched on. They are about a third of the weight parameters in the
    most_freq, reverse and sort reference programs and none in hist (QA audit, compiled);
  - the alpha = 0 point, now hollow with a dashed segment to 0.25, since the rate changes there;
  - per-point error bars in place of a band interpolated between grid points;
  - the reference labels ("compiled start", with values), print size and grayscale contrast;
  - guards for missing points or references and values below the axis floor, plus tests,
    including byte-identical regeneration;
  - second round: error bars drawn above the markers (TracrBench's were hidden), an explicit
    Agg canvas (the layout, and so the PDF bytes, depended on the matplotlib backend), the
    y-label wording, and one reference label below its line even on a tie.
  - third change (Jan 2): drawn in the shared paper style (`rasping.style`, F65), with the
    references in their methods' colours (GP vermillion, compiled blue).
  - fourth change (Jan 2, the user's decision): the figure and caption explain the result
    simply. The rate marking (hollow alpha-0 point, dashed segment), the formula x-label and the
    long caption caveats are gone. The different tuned rates are not a soundness issue: every
    start's rate was chosen by the same tuning procedure on the same tuning split. The paper
    text says the starts have slightly different tuned hyper-parameters.

  The caption says: pass@1 (%) against alpha per benchmark, 95% CIs over mutants, compiled and
  GP as reference lines, and the repair threshold.

  The 0.99 figure is for the appendix.

### F65 — One figure style for the paper; stale pre-tuning v2 artifacts — `fixed` (style) / `open` (stale artifacts) (Jan 2, 2027)

- **Style.** The figures were mostly matplotlib defaults drawn at 11–18 in and shrunk into the
  page, so their type sizes differed (fig. 7's legends printed at about 3 pt), and one method
  changed colour between figures (GP blue in fig. 4, red in the pass@1-by-order plots; GBPR
  green in fig. 4). `rasping/style.py` now holds one style, applied with `@paper_style` to every
  figure function: the TMLR text width (6.5 in) with 8 pt labels and 7 pt ticks, light y-grid,
  no top or right spines, frameless legends, and one Okabe-Ito colour per method
  (`METHOD_COLORS`: compiled blue, rescaled orange, Xavier green, mixed purple, GP vermillion,
  BFS dark grey; greys for before-repair, ties and references).
- **Contents unchanged.** Same data, panels, axes and values. Only presentation changed:
  per-panel legends merged into one, axis labels shared across panels (`supxlabel`), the
  histogram medians moved from legends to a note beside the median line, and the histograms'
  suptitles dropped (the caption carries them). Regenerated: v1_tmlr figs. 3, 4, 5, 7, 8, 9
  and 10, the v2 `eval_*_pass1_by_order_*` figures and `noise_sweep_*`. The tables came out
  byte-identical, and the figures regenerate byte-identically, also under `MPLBACKEND=pdf`.
  Figs. 1 and 6 (trajectories, `experiments/trajectories/plot.py`) need raw `trajectory.pkl`
  files and keep the old style.
- **Stale artifacts (open).** Rerunning `main_repair/analyze.py --version v2` changes the
  committed `v2_*` tables and `v2_pass1_by_order_*` figures (pre-tuning v2 analysis, before
  F59's dedupe), and `--benchmark tracrbench` now fails its completeness check (3,123 of
  10,278 runs missing). The evaluation artifacts (`eval_*`, F61) supersede them. They were
  left as committed; delete them or regenerate them deliberately, not as part of a restyle.
- **v2 figure set (Jan 2, `experiments/evaluation/plot.py`).** Figures built from the tuned
  evaluation (F61) and the tuned GP, replacing the v1-only figures in the resubmission (the v1
  ones stay, restyled, for the record):
  - `eval_pass1_<t>`: headline pass@1 per method and benchmark (no figure before);
  - `eval_by_order_<t>`: the three per-benchmark by-order plots as one figure;
  - `eval_accuracy`: % of runs with test error at most x (symlog axis, both thresholds marked),
    with the buggy programs before repair. Replaces the before/after histograms (v1 figs. 3, 7)
    and shows the near misses: every Xavier run is within 1% test error, 67% exact on RaspBugs;
  - `eval_curves`: median and IQR validation accuracy over training per start (the v2 fig. 10).
    Validation runs after 0-based epochs 0, 10, ..., so evaluation i follows 10i + 1 epochs;
    v1 fig. 10 plots it at 10i (one epoch early; cosmetic, left as is);
  - `eval_time_<t>`: % of runs repaired within a wall-clock time, GBPR vs GP. The caption must
    give the hardware: GBPR runs shared a GPU 8 ways (`--pack 8`), GP ran on CPUs, and GBPR
    runs end at early stopping, GP runs when the training set is fit;
  - `eval_size_<t>`: TracrBench pass@1 by quartile of compiled parameters (797 to 3.4M);
    InterpBench has no architectures table, so it is left out;
  - `eval_paired_<t>`: forest plot of the paired differences, CIs over mutants and programs;
  - `tuning_sensitivity`: tuning mutants repaired per learning rate (every start, mixed
    included) and per GP setting. It shows what a reviewer will ask about: GP's choice
    (population 128) is at the registered edge of its grid, still rising. The edge is by design
    (F60): generation 0 alone uses 2,560 of the 5,000-program budget at 128, so larger
    populations would spend it before evolving. The non-compiled GBPR starts sit near the
    ceiling of the tuning split.
  - tables `eval_main_<t>` (pass@1 [CI] per method x benchmark) and `eval_cost`
    (median minutes per run, all runs and repaired runs).
- **Main text vs appendix (Jan 2, 2027; the user's decision):** the main paper shows only
  repaired = test accuracy 1 (every `_100` artifact, `eval_cost`, `eval_curves`,
  `tuning_sensitivity`); the `_99` versions and `eval_accuracy` go to the appendix. So the
  headline figure and table were split per threshold (`eval_pass1_<t>`, `eval_main_<t>`); the
  figure now shows one filled point per method.
- **Per-program breakdown (Jan 2, 2027):** `eval_per_program_<t>` (each program's pass@1 as a
  line through GBPR's starts in sweep order, GP apart, pooled pass@1 marked) and
  `eval_per_program_<b>_<t>.tex` (every program x headline method, pooled row last). Both read
  `noise_eval_<b>_per_program.csv`, checked against the evaluation runs on the shared methods.
- **QA audit (Jan 2, 2027; 4 reviewers + adversarial verifiers):** every number in the new
  tables and figures was recomputed independently from `runs.csv` and matches (pass@1 to 0.1,
  CIs to 0.2, all cost medians, the by-order, size, time and accuracy curves). Fixed:
  - `eval_pass1`: the hollow >= 0.99 marker hid the filled = 1 marker where they coincide (GP
    on every benchmark); since superseded by the per-threshold split (one point per method);
  - `tuning_sensitivity`: xavier's curve was hidden under alpha 0.25's (identical counts);
    the mixed starts now have their own panel, and the y label gives n = 116;
  - `noise_sweep`: saved outside the style context (Type 3 fonts, wider padding); the
    alpha 0 and 1 points now take the rescaled and Xavier colours;
  - `eval_curves`: stopped runs were held at their last validation accuracy, not at the model
    they return (the best; `held_matrix(hold="max")`);
  - `eval_time`: the x axis started at 10 s, hiding GP runs repaired in under 10 s (5-25%);
    labels now say "until the run ends";
  - `eval_paired`: one x scale for all panels, filled points, a legend for the two CIs;
  - fig3/fig7 (restyle): the before-median at 0% sat on the spine and 1-2-mutant bins hid
    under it; the x axis now runs from -3 to 103 and bars have a same-colour edge;
  - `share_at_least` / `share_repaired_within` raise on NaN (no NaN in current data);
  - F64's case_17/case_22 sentence (both pilot-selected; alpha 0.5 only ties on case_17).

  Left for the captions or the text: the cost table and time figure measure time to run end
  (GBPR trains on through the 500-epoch patience; its first validation fit comes at about 2%
  of its epochs) on different hardware; the RaspBugs program interval rests on 4 programs;
  at 0.99 Xavier's bootstrap CI collapses to [100, 100]; `eval_size` CIs are over mutants
  while size is largely a property of the program (58), and RaspBugs has sizes but is not
  shown. Open, for a decision: InterpBench without case_14 (F62) reverses Xavier vs GP at 1.0
  (85.9 vs 84.0; with it 80.7 vs 85.0); no rescaled run at 1e-3 exists on RaspBugs, so the
  sweep's alpha 0 -> 0.25 step there also changes the rate (TracrBench tuning: rescaled gets 114 at 1e-3 vs 116 at 3e-4
  on validation, so the rate alone is unlikely to explain +28 points).
- **QA audit, round 2 (Jan 2, 2027; 4 reviewers + verifiers, with the TMLR decision letter):**
  every value of the new tables (164 per-program rows, pooled rows, mutant counts) recomputed
  from `runs.csv` with 0 mismatches; the sweep and evaluation summaries agree exactly on the
  shared methods. Fixed:
  - `eval_per_program`: RaspBugs names now have leader lines; tied dots (up to 38 TracrBench
    programs at 100%) are spread side by side; a gap after compiled and "rescaled (alpha = 0)",
    "Xavier (alpha = 1)" ticks; noise-pilot programs drawn darker (the F64 caveat);
  - `eval_per_program_tracrbench_*.tex` in footnotesize (58 rows, one page);
  - `eval_pass1`: 99.7 no longer prints as "100"; x label wording;
  - `eval_curves` now shows the % of runs that fit the validation set after each epoch count:
    median validation accuracy sat near 100% for every start (RaspBugs compiled median 99.94%)
    while test pass@1 is 42-67%, so it hid the differences;
  - `noise_sweep`: y axis from 0 like every other pass@1 axis (was 30, which enlarged the
    RaspBugs peak); compiled reference labelled like elsewhere;
  - `tuning_sensitivity`: the chosen GP tournament size in GP's colour;
  - `scripts/reproduce_paper.py --version v2` runs the tuned evaluation and the sweep (it ran
    the stale pre-tuning analyses).

  For the text: on RaspBugs pooled and per-program views disagree because of most_freq (273 of
  805 mutants): Xavier - GP is -9.3 pooled but Xavier is ahead on 3 of 4 programs; the mixed
  starts appear only in the headline views (by order, paired, time, size, cost use compiled,
  rescaled, Xavier, GP).
- **Review coverage (round 2 vs the TMLR decision letter):**
  - answered: TracrBench (and InterpBench); reframing around random init (headline sweep);
    more mutants, by mutation order, against GP;
  - not answered, data exist: BFS in the tuned evaluation (RaspBugs BFS covers all 805
    evaluation mutants, budget 5,000, pass@1 70.1%; TracrBench 703 of 1,014; none for
    InterpBench); GP pass@1 against programs generated (Zf9r's budget question; tuned GP
    rises 69.3 -> 76.3 on RaspBugs between 4,000 and 5,000 programs);
  - not answered, needs an experiment: random init across specification sizes (v1 spec size
    is compiled-only, pre-tuning); a start from an unrelated compiled program (the init
    pilot's `from:<job_id>` arm used same-program shape twins, pre-tuning, F50 caveat);
    decompiling repaired networks (no work yet);
  - text only: the method's name (`config.METHOD_LABEL` is still "GBPR") and related work.
### F33 — Oracle accuracy round-tripped through pandas — `obsolete` (F35)
- 80 `oracle_accuracy_50` values in the v1 manifest (`raspbugs_v1.jsonl.gz`) carried float
  noise (0.9400000000000001) from the v1 pandas JSON round trip. All 80 were Dyck mutants, so
  none is in the current benchmark.

### F66 — TracrBench rule 3 misses programs whose output depends only on length — `open` (Jan 2, 2027)
- **Evidence (QA audit round 2):** rule 3 of `config.TracrBenchRules` excludes programs that a
  constant output sequence or the identity solves. `index_parity` (`[i % 2 for i in
  range(len(sequence))]`) passes it (`const_baseline` 0.0, because lengths vary), yet its output
  depends only on the length: a predictor that ignores the values is exact. It is included,
  with 18 evaluation mutants, at 100% for every method at both thresholds.
- **Impact:** small: 18 of 1,014 TracrBench evaluation mutants, the same for every method, so no
  comparison changes; it slightly raises every method's pooled pass@1. Other included programs
  were not checked systematically for length-only outputs.
- **Not changed:** the rules stay as fixed before results (CLAUDE.md). The paper can note it;
  a sensitivity without index_parity is cheap if wanted.

### F67 — BFS in the tuned evaluation; specification size for the starts — `decision` (Jan 2, 2027)
- **Why:** the TMLR decision asks for the random-initialization study "compared against the
  symbolic baselines" (plural) and "across specification sizes" (cF3q: "needs many
  examples"). The tuned evaluation had only GP; v2 had no spec-size study (v1's is compiled
  only, pre-tuning). The user's decisions, Jan 2, after the evaluation results.
- **BFS (`EvaluationDesign.bfs_budget`, = GP's budget 5,000):** one deterministic run per
  evaluation mutant, nothing to tune, the symbolic baselines' defaults (eval timeout 30 s, no
  depth limit). Records in `runs/symbolic_baselines[_<b>]/bfs_budget5000/`, collected with
  `experiments/symbolic_baselines/collect.py --method bfs --evaluation` into
  `results/v2/bfs_evaluation_<b>/` (keeps `mem_limit_gb`, which the killed-worker rule needs).
  - RaspBugs: the existing 847 records (805 evaluation mutants), identical to the committed
    table; pass@1 70.1% (above xavier's 67.0 at 1.0, below GP's 76.3).
  - TracrBench: 703 of 1,014 reused from the older TracrBench worktree (commit bcdb21c72's code;
    BFS search, `baselines/common.py` and TracrBench data unchanged since; every record's
    source matches the current manifest; pre-launch review); 311 new runs. Two reused records
    had workers killed with no recorded limit, so they are rerun at 128 GB (GP's rule, F37).
  - InterpBench: 326 new runs. 32 GB, 24 h per CPU job (the longest TracrBench run took 16 h).
  - Analysis: arm "BFS" in every evaluation figure and table (`evaluation/analyze.py:bfs_runs`
    refuses incomplete data and killed-worker records below 128 GB), plus `eval_budget_<t>`
    (GP and BFS pass@1 against candidates evaluated, for Zf9r's budget question).
- **Spec size (`config.SpecSizeDesign`, `experiments/spec_size_starts/`):** RaspBugs' 805
  evaluation mutants x rescaled, mixed:0.25, xavier (tuned rates) x N in 100, 1k, 5k, 10k, 25k
  (validation N // 8), seed 1; N = 40k reuses the evaluation's seed-1 runs. alpha 0.25 was
  picked after the evaluation (descriptive). compiled is not rerun.
  - **Review fix (before launch):** epochs and patience are scaled so every N has the
    evaluation's gradient-step budget and patience (78,500 steps). Unscaled, N = 100 would get
    500 steps of patience, and F2 showed short patience stops rescaled early but not xavier, so
    the small-N comparison would have measured the stopping rule.
  - Caveat: at each N all mutants of a program share one subsample (seed 1); mutant CIs leave
    out the draw of the specification.
  - Cost (revised by the fix): each run now trains about as many steps as a full-size run,
    about 5,600 run-hours (mean run times of the evaluation), roughly 700 GPU-h at 8 per A100.
- **Pre-launch review fixes:** the BFS launcher's `--evaluation` requires bfs at the budget;
  `--rerun-killed` (with `--mem-gb 128`) moves killed records aside and submits only those;
  collection keeps `mem_limit_gb`; tests in `tests/test_spec_size_starts.py`.

### F68 — On InterpBench the symbolic baselines score unscored positions — `open` (Jan 2, 2027)
- **Evidence (pre-launch review):** `baselines/common.py` compares a candidate's outputs with the
  target list including `None` positions; GBPR masks them (`data.UNSCORED`). Every test target
  has `None` in case_01, case_06, case_13 and case_38.
- **Impact:** GP and BFS need to match positions GBPR ignores on those 4 programs, a slightly
  stricter criterion than GBPR's there; GP and BFS stay comparable with each other. Probably
  small; not fixed (it would change the registered GP evaluation). The paper can note it.

### F34 — Golden training numerics are only bit-exact on the recording machine — `fixed` (test)
- **Evidence:** CI (GitHub runner, 4 vCPUs) failed `test_golden_training` for most_freq, sort
  and shuffle_dyck. Pinning this machine to 4 or 1 cores (`taskset`) fails it too. Compiled
  weights, encodings and accuracies match everywhere. Training losses agree closely in the
  first epoch (to ~1e-12 locally, 2e-6 relative on CI), then diverge: by epoch 4, most_freq is
  off by 2.1%. Cause: XLA's CPU backend splits
  reductions by thread count and ISA, so the summation order changes. The compiled models'
  sharp logits and Adam amplify those last-bit differences within a few steps.
- **Consequence:** the "new code = v1 code to 1e-9" claim holds on the recording machine
  (16 threads), where it was established. The same holds for any v1-vs-v2 training comparison:
  differences in late-epoch numbers between machines are expected and are not bugs. It is no
  concern for the paper's results, which are pass rates at the 0.99 threshold over many mutants.
- **Fix (test only):** a first-epoch tolerance doesn't work either. On another runner, the
  most_freq validation loss differed by 1.1e-3 after four steps, more than a 1% learning-rate
  change causes (2.5e-4). By default `tests/test_golden.py` now checks:
  - weights, encodings and accuracies exactly;
  - the Xavier-init training runs to 1e-7. They are well-conditioned: ~1e-16 noise across
    thread counts, against >=1.3e-4 for a 1% learning-rate change. This is the tight trainer check;
  - the compiled-init runs' losses to 10%, as a sanity check only.

  `pytest --golden-exact` restores the full 1e-7 comparison of every run, including the
  trained weights, for use on the recording machine. Golden values unchanged.
- **Related:** the CI log warns about `os.fork()` with JAX during `test_golden_search`. That only
  happens because other tests in the same pytest process have imported JAX. The baselines on
  their own do not load JAX (F32).
