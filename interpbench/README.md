# InterpBench mutants

This benchmark mutates the programs of **InterpBench** (Gupta, Arcuschin, Kwa & Garriga-Alonso,
2024, [arXiv:2407.14494](https://arxiv.org/abs/2407.14494),
[github.com/FlyingPumba/InterpBench](https://github.com/FlyingPumba/InterpBench), MIT licence; the code in `source/` is
derived from it, and its copyright notice is in `LICENSE`).
It uses the same mutation operators, oracle rule and benchmark rule as TracrBench.

InterpBench's RASP programs are its `cases/case_<k>.py`. Cases 40–131 are TracrBench's
programs, already a benchmark here. The remaining cases are 1–39; there are no cases 16 and 27,
and the IOI cases are not RASP. That leaves 37 candidates. The paper says the programs were
written with GPT-4. Their ground truth is the program's own output, which is also what our
oracle compares a mutant against.

```python
from rasping import programs
from rasping.benchmarks import INTERPBENCH
programs.interpbench_programs()          # the 24 included programs, case_01 ... case_38
programs.get("case_13").vocab            # each keeps its authors' domain
```

## Which cases are included

The rules were fixed on Dec 15, 2026, before any program was imported. They are
`config.InterpBenchRules`. A case is included if all of these hold:

1. **It runs and compiles** in our Tracr, in its authors' domain. That means the case's own
   vocabulary, maximum and minimum length, and causal setting, with Tracr's default
   `mlp_exactness` (100), which InterpBench uses.
2. **It compiles correctly.** The compiled model reproduces `rasp.evaluate` of the program on
   every test example.
3. **It is not trivial.** Neither one constant output sequence nor copying the input reaches
   50% exact match on the test split, scored as the model is scored: positions whose output is
   None don't count (F47).
4. **It is not a duplicate.** Its source, with helpers inlined, differs from every included
   case with a lower number and from every RaspBugs and TracrBench program.

Result: 24 of 37 included. The 13 excluded:

| Case | Program | Reason |
|---|---|---|
| 3, 39 | fraction of `x` so far (39 is case 3 with length 59) | numerical output |
| 4 | pair balance | numerical output |
| 5 | shuffle-Dyck (balanced brackets) | trivial: an all-0 output matches 81% |
| 8 | identity | trivial: copying the input matches 100% |
| 24 | first occurrence of each token | trivial: copying the input matches 100% |
| 10 | symmetric words | trivial: copying the input matches 100% (F47) |
| 19 | remove consecutive duplicates | trivial: copying the input matches 100% (F47) |
| 21 | unique tokens | trivial: copying the input matches 100% (F47) |
| 23 | palindrome words | trivial: copying the input matches 100% (F47) |
| 12 | detect the pattern `abc` | trivial: an all-0 output matches 69% (F47) |
| 32 | boundaries between token types | trivial: one constant output matches 57% (F47) |
| 7 | histogram | duplicate of RaspBugs `hist` |

How the rules were applied:

- **Numerical outputs (rule 2).** Exact match (the oracle) and gradient-based repair both need
  a categorical output, which `Model` decodes. A numerical output cannot be scored.
- **Duplicates across benchmarks (rule 4).** A RaspBugs or TracrBench program's entry
  function gets its arguments from the registry, not from its source. So a case counts as a
  duplicate when its `make_program()` only calls one function with `rasp.tokens` and
  constants, and the functions it reaches have the same source up to names
  (`programs.canonical_source`).
- **Cases 2 (reverse) and 9 (sort) stay.** InterpBench's code differs from RaspBugs': for
  example, its `make_reverse` calls `make_length()` inline rather than using a module-level
  `length`. Its domains also differ (26 letters; digits 0–9). TracrBench's `sorting` stayed
  next to RaspBugs' `sort` in the same way.
- **None outputs (rule 3, F47).** Cases 10, 19, 21 and 23 output a token where it is kept and
  None elsewhere, so copying the input is right on every scored position. The first import
  (Dec 15) compared whole outputs, None included, and so included these six cases. The audit of
  Dec 20 found this, before any repair had run; the fix applies the rule as written.
- **Case 5 (shuffle-Dyck).** Its sampler draws balanced and unbalanced inputs half and half.
  There are only a few thousand balanced inputs of length 3–9, so after deduplication 81% of
  the 50,000 distinct inputs are unbalanced. That is the F35 problem, and rule 3 excludes it.

## Sources and specifications

Each included case becomes one module, `source/<name>.py`, containing:

- `from tracr.rasp import rasp` and the standard-library imports the code uses;
- the InterpBench helpers it reaches (`shift_by`, `make_hist`, ...), copied from
  `common_programs.py` without their no-op decorators, so that mutations reach them too, as in
  RaspBugs;
- the case's own functions that it reaches;
- `make_program()`, which holds the body of the case's `get_program`.

Specifications are in `data/interpbench/<name>_{train,val,test}.jsonl.gz`. The inputs come
from the case's own sampler where it has one (cases 1 and 17; case 5 is excluded). Otherwise
lengths and tokens are drawn uniformly. Each specification has 50,000 distinct inputs (seed 0),
or every input when the domain is smaller (7 cases; case 15 has only 750). The outputs come
from `rasp.evaluate`, and the data is split 80/10/10. Positions whose output is None, such as
past the end of a shift, are not scored. An input whose outputs are all None has nothing to
score, so it is dropped (F46; only cases 10, 19 and 23 have such inputs, and all three are
excluded).

The cases import InterpBench's package, whose base class needs PyTorch and TransformerLens.
`import_programs.py` runs them against a stand-in package instead. The stand-in contains
InterpBench's own `vocabs.py`, `common_programs.py` and `program_evaluation_type.py`, plus a
base class with their defaults: length 4–10 including BOS, causal attention, and their
`gen_random_input_output`.

## Pipeline

```
git clone https://github.com/FlyingPumba/InterpBench <dir>
git -C <dir> checkout 220791e4a9cd29957ed5edfa445e7c09152d7298
python interpbench/import_programs.py --repo-dir <dir> --workers 16    # step 0, about 2 min
python interpbench/launch_mutations.py --partition <cpu partition>     # step 1, one job per program
python raspbugs/build_manifest.py --root interpbench                    # step 2
```

The models are small: 465 to 223,474 parameters.

## Mutants

Generated Dec 15–16, 2026: one CPU job per program, orders 1–5 (array 18715033). There are
**326 mutants of 17 programs**, 20 per program except case 15, which has 6. By order:
69, 60, 79, 62 and 56. Duplicates are dropped before the 20 per program are drawn (F59); the
manifest drawn before that rule (328 mutants) is kept read-only as
`interpbench_pre_f59.jsonl.gz` and shares 226 mutants with this one. (The first manifest had 408 mutants of 21 programs; F47 removed the 80
mutants of cases 10, 12, 21 and 32 and changed no other selection.)

- **7 programs have no mutant:** cases 26, 28, 29, 34, 35, 36 and 37. They have buggy
  mutants, but none is representable. Most of these programs map each token to a string
  (mirror, abbreviate, alternate capitalisation, ...). Tracr derives a Map's output
  vocabulary from the function, so a mutation changes it, and some correct output then
  cannot be produced at all (the benchmark rule, F6). For example, case 37's
  `NotEq -> Eq` mutant can no longer output 5 of the 8 correct words.
- **777 mutants are `UNKNOWN_FAILURE`.** cosmic-ray reports `no-test`: the mutation was not
  run. Case 30 accounts for 198 of them; its mutations are in a chained comparison
  (`lower <= int(x) <= upper`).
- **5 mutants are `TIMEOUT`:** 4 of case 9 and 1 of case 22.
