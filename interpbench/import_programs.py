"""Import the InterpBench programs and build their specifications (step 0 of the pipeline).

Reads `circuits_benchmark/benchmark/cases/case_<k>.py` of an InterpBench checkout at the pinned
commit (`config.INTERPBENCH`), applies the inclusion rules (`config.InterpBenchRules`) to each
case and writes

    programs.json                 every case: included or not (with the reason), domain,
                                  description, size, trivial baselines
    source/<name>.py              the RASP source of each included case (mutated in step 1):
                                  the helpers it uses, its own functions, and `make_program()`
                                  (the body of the case's `get_program`)
    ../data/interpbench/<name>_{train,val,test}.jsonl.gz
                                  the specification (see the rules), split 80/10/10

    git clone https://github.com/FlyingPumba/InterpBench <dir> && git -C <dir> checkout <commit>
    python interpbench/import_programs.py --repo-dir <dir> [--workers 8]

The cases import InterpBench's package, whose base class pulls in PyTorch and TransformerLens.
They are executed against a stand-in package instead: InterpBench's own `vocabs.py`,
`common_programs.py` and `program_evaluation_type.py`, and a base class with InterpBench's
defaults (length 4-10 with BOS, causal attention) and its `gen_random_input_output`.
"""

from __future__ import annotations

import ast
import itertools
import json
import multiprocessing as mp
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import click

from rasping.config import DATA_DIR, INTERPBENCH, INTERPBENCH_DIR

TIMEOUT_S = 1800  # per case
STALL = 200_000  # a sampler that draws this many inputs in a row without a new one is exhausted
BENCH = Path("circuits_benchmark/benchmark")

BASE_CASE = '''
import random
from typing import Sequence

import numpy as np

from circuits_benchmark.benchmark.vocabs import TRACR_BOS, TRACR_PAD


class TracrBenchmarkCase:
    """Stand-in for InterpBench's base class: its defaults and its sampling helper."""

    def get_max_seq_len(self) -> int:  # with BOS
        return 10

    def get_min_seq_len(self) -> int:  # with BOS
        return 4

    def supports_causal_masking(self) -> bool:
        return True

    def get_correct_output_for_input(self, input: Sequence) -> Sequence:
        return self.get_program()(input)

    def gen_random_input_output(self, vals, min_seq_len, max_seq_len):  # InterpBench's code
        seq_len = random.randint(min_seq_len, max_seq_len)
        pad_len = max_seq_len - seq_len
        pad = [TRACR_PAD] * pad_len
        sample = np.random.choice(vals, size=seq_len - 1).tolist()
        output = self.get_correct_output_for_input(sample)
        input = [TRACR_BOS] + sample + pad
        output = [TRACR_BOS] + output + pad
        return input, output
'''


def stand_in(repo: Path, root: Path) -> None:
    """Write the stand-in `circuits_benchmark` package to `root`."""
    bench = root / BENCH
    (root / "circuits_benchmark/transformers").mkdir(parents=True)
    bench.mkdir(parents=True)
    for d in (root / "circuits_benchmark", root / "circuits_benchmark/transformers", bench):
        (d / "__init__.py").write_text("")
    for f in ("vocabs.py", "common_programs.py", "program_evaluation_type.py"):
        shutil.copy(repo / BENCH / f, bench / f)
    (bench / "tracr_benchmark_case.py").write_text(BASE_CASE)
    (root / "circuits_benchmark/transformers/hooked_tracr_transformer.py").write_text(
        "HookedTracrTransformerBatchInput = list\n")


# --------------------------------------------------------------------------- source


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _unparse(fn: ast.FunctionDef) -> str:
    fn = ast.fix_missing_locations(fn)
    fn.decorator_list = []  # InterpBench's decorators (only_non_causal, ...) return the function
    return ast.unparse(fn)


def program_source(case_src: str, helpers_src: str, case: int) -> str:
    """The case's program as one module: imports, the helpers and case functions it reaches
    (InterpBench's order), and `make_program()` with the body of `get_program`."""
    tree, helpers = ast.parse(case_src), ast.parse(helpers_src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == f"Case{case}")
    get_program = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_program")
    entry = ast.FunctionDef(name="make_program", args=ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=get_program.body, decorator_list=[], returns=None, type_params=[])
    own, lib = _functions(tree), _functions(helpers)
    reached, todo = set(), set(_names(entry))
    while todo:
        name = todo.pop()
        if name in reached or (name not in own and name not in lib):
            continue
        reached.add(name)
        todo |= _names(own.get(name) or lib[name])
    # the case's own definitions shadow the library's
    fns = [f for n, f in lib.items() if n in reached and n not in own]
    fns += [f for n, f in own.items() if n in reached]
    body = [_unparse(f) for f in fns] + [_unparse(entry)]
    used = set().union(*(_names(ast.parse(b)) for b in body))
    imports = ["from tracr.rasp import rasp"]
    for node in tree.body + helpers.body:  # the stdlib imports the code uses
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("circuits_benchmark", "tracr")):
            continue
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        names = [a for a in node.names if (a.asname or a.name).split(".")[0] in used]
        if names:
            line = ast.unparse(type(node)(**{**node.__dict__, "names": names}))
            if line not in imports:
                imports.append(line)
    # ending with a newline: cosmic-ray's diffs of a file without one do not apply
    return "\n".join(imports) + "\n\n\n" + "\n\n\n".join(body) + "\n"


def function_fingerprint(source: str) -> str:
    """Canonical source (`programs.canonical_source`) of a module's functions, without imports."""
    from rasping import programs

    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return programs.canonical_source(ast.unparse(tree))


def thin_wrapper(source: str) -> bool:
    """Whether `make_program` only calls another function with `rasp.tokens` and constants."""
    fn = _functions(ast.parse(source))["make_program"]
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) \
            or not isinstance(fn.body[0].value, ast.Call):
        return False
    call = fn.body[0].value
    args = call.args + [k.value for k in call.keywords]
    return isinstance(call.func, ast.Name) and all(
        isinstance(a, ast.Constant) or ast.unparse(a) == "rasp.tokens" for a in args)


def without_wrapper(source: str) -> str:
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "make_program")]
    return ast.unparse(tree)


# --------------------------------------------------------------------------- specification


def domain_size(vocab, min_len: int, max_len: int) -> int:
    return sum(len(vocab) ** n for n in range(min_len, max_len + 1))


def specification(case_obj, sop, vocab, min_len: int, max_len: int) -> tuple[list, str]:
    """Rule 5: (input, output) pairs with BOS, and how they were drawn."""
    import numpy as np
    from tracr.rasp import rasp

    random.seed(INTERPBENCH.spec_seed)
    np.random.seed(INTERPBENCH.spec_seed)
    vals = sorted(vocab, key=repr)
    own = "sample_data" in type(case_obj).__dict__
    if not own and domain_size(vals, min_len, max_len) <= INTERPBENCH.spec_size:
        inputs = [list(t) for n in range(min_len, max_len + 1) for t in itertools.product(vals, repeat=n)]
        how = "every input"
    else:
        seen, inputs, stall = set(), [], 0
        while len(inputs) < INTERPBENCH.spec_size and stall < STALL:
            if own:  # InterpBench's sampler, in batches; lengths with BOS
                batch = [[t for t in x[1:] if t != "PAD"] for x in case_obj.sample_data(
                    1000, min_len + 1, max_len + 1)[0]]
            else:
                batch = [[vals[i] for i in np.random.randint(len(vals), size=np.random.randint(
                    min_len, max_len + 1))] for _ in range(1000)]
            for x in batch:
                key = tuple(x)
                if key in seen:
                    stall += 1
                    continue
                seen.add(key)
                stall = 0
                inputs.append(x)
                if len(inputs) == INTERPBENCH.spec_size:
                    break
        how = ("the case's sampler" if own else "uniform lengths and tokens") + (
            "" if len(inputs) == INTERPBENCH.spec_size else ", exhausted")
    spec = [(["BOS"] + x, ["BOS"] + list(rasp.evaluate(sop, x))) for x in inputs]
    scored = [(x, y) for x, y in spec if any(t is not None for t in y[1:])]
    if len(scored) < len(spec):  # None targets are not scored, so these rows carry no information
        how += f", {len(spec) - len(scored)} with no scored position dropped"
    return scored, how


def matches(pred, target) -> bool:
    """Exact match as `Model.exact_match` scores it: None targets are not scored."""
    return all(p == t for p, t in zip(pred, target) if t is not None)


# --------------------------------------------------------------------------- rules


def analyse(item: tuple[int, str, str]) -> dict:
    """Apply rules 1-3 to one case; returns its record and, if included, its source and spec."""
    case, root, repo = item
    sys.path.insert(0, root)
    from tracr.rasp import rasp

    from rasping import _jax_setup, data, programs  # noqa: F401  (x64 etc.)
    from rasping.model import Model

    name = f"case_{case:02d}"
    rec = {"name": name, "case": case, "included": False, "reason": None}
    case_src = (Path(repo) / BENCH / f"cases/case_{case}.py").read_text()
    try:
        mod = programs.module_from_source(case_src, f"interpbench_case_{case}")
        obj = getattr(mod, f"Case{case}")()
        rec["description"] = obj.get_task_description()
        vocab = sorted(obj.get_vocab(), key=repr)
        max_len, min_len = obj.get_max_seq_len() - 1, obj.get_min_seq_len() - 1  # without BOS
        causal = bool(obj.supports_causal_masking())
        rec.update(vocab=vocab, max_len=max_len, min_len=min_len, causal=causal)
        source = program_source(case_src, (Path(repo) / BENCH / "common_programs.py").read_text(), case)
        sop = programs.module_from_source(source).make_program()
        ref = obj.get_program()
    except Exception as ex:  # rule 1
        rec["reason"] = f"does not run: {type(ex).__name__}: {str(ex)[:120]}"
        return rec
    rec["numerical_output"] = rasp.is_numerical(sop)
    if rec["numerical_output"]:  # rule 2: Model decodes and scores categorical outputs only
        rec["reason"] = "numerical output: exact match (the oracle) and repair need a categorical output"
        return rec
    try:
        spec, rec["spec_inputs"] = specification(obj, ref, vocab, min_len, max_len)
    except Exception as ex:  # rule 1
        rec["reason"] = f"does not run: {type(ex).__name__}: {str(ex)[:120]}"
        return rec
    assert all(list(rasp.evaluate(sop, x[1:])) == y[1:] for x, y in spec[:200]), \
        "the inlined source differs from the case"
    train, val, test = data.split_train_val_test(spec)
    rec["n_examples"] = len(spec)
    try:
        model = Model(sop, vocab, max_len, name, mlp_exactness=INTERPBENCH.mlp_exactness, causal=causal)
        rec["n_params"] = model.n_params
        rec["n_layers"] = len(model.params)
        rec["test_accuracy"] = float(model.exact_match(test).mean())
    except Exception as ex:  # rule 1 (or rule 2: no categorical output to score)
        rec["reason"] = f"does not compile: {type(ex).__name__}: {str(ex)[:120]}"
        return rec
    outs = [tuple(y[1:]) for _, y in test]
    values = {v for y in outs for v in y}
    values.discard(None)
    rec["const_baseline"] = max(sum(matches([c] * len(y), y) for y in outs) for c in values) / len(test)
    rec["identity_baseline"] = sum(matches(x[1:], y) for (x, _), y in zip(test, outs)) / len(test)
    if rec["test_accuracy"] < 1.0:  # rule 2
        rec["reason"] = f"compiled program is wrong on {1 - rec['test_accuracy']:.1%} of the test split"
    elif max(rec["const_baseline"], rec["identity_baseline"]) >= INTERPBENCH.max_trivial_accuracy:  # rule 3
        rec["reason"] = (f"trivial: constant {rec['const_baseline']:.0%}, "
                         f"identity {rec['identity_baseline']:.0%} exact match")
    else:
        rec["included"] = True
    return {**rec, "_source": source, "_splits": (train, val, test)}


def other_benchmarks() -> dict[str, str]:
    """Function fingerprint -> name, of every RaspBugs and TracrBench program (rule 4)."""
    from rasping import programs

    return {function_fingerprint(p.source_path.read_text()): f"{p.benchmark} {p.name}"
            for p in programs.all_programs() + programs.tracrbench_programs()}


def dedupe(records: list[dict]) -> None:
    """Rule 4. Within InterpBench: the same source (`programs.canonical_source`) as an included
    case with a lower number. Against RaspBugs and TracrBench, whose entry functions take their
    arguments from the registry rather than the source: the same functions, when `make_program`
    only calls one of them with `rasp.tokens` and constants."""
    from rasping import programs

    others, first = other_benchmarks(), {}
    for rec in sorted(records, key=lambda r: r["case"]):
        if not rec["included"]:
            continue
        key = programs.canonical_source(rec["_source"])
        other = others.get(function_fingerprint(without_wrapper(rec["_source"]))) \
            if thin_wrapper(rec["_source"]) else None
        if key in first:
            rec["included"], rec["reason"] = False, f"duplicate of {first[key]} (same source up to names)"
        elif other:
            rec["included"], rec["reason"] = False, f"duplicate of {other} (same functions up to names)"
        else:
            first[key] = rec["name"]


def checkout(repo_dir: str | None, tmp: Path) -> Path:
    if repo_dir is None:
        repo = tmp / "InterpBench"
        subprocess.run(["git", "clone", "-q", INTERPBENCH.repo, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", INTERPBENCH.commit], check=True)
    else:
        repo = Path(repo_dir).resolve()
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != INTERPBENCH.commit:
        raise click.UsageError(f"{repo} is at {head}, expected {INTERPBENCH.commit}")
    return repo


@click.command()
@click.option("--repo-dir", default=None, help="InterpBench checkout at the pinned commit (default: clone)")
@click.option("--workers", default=8, show_default=True)
@click.option("--only", multiple=True, type=int, help="Only these cases (no files written; for checks)")
def main(repo_dir, workers, only):
    from rasping import data, programs

    with tempfile.TemporaryDirectory() as tmp:
        repo = checkout(repo_dir, Path(tmp))
        root = Path(tmp) / "stand_in"
        stand_in(repo, root)
        cases = [k for k in INTERPBENCH.cases if not only or k in only]
        records = []
        with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
            futures = [(k, pool.apply_async(analyse, ((k, str(root), str(repo)),))) for k in cases]
            for k, f in futures:
                try:
                    rec = f.get(timeout=TIMEOUT_S)
                except mp.TimeoutError:
                    rec = {"name": f"case_{k:02d}", "case": k, "included": False,
                           "reason": f"timeout (> {TIMEOUT_S} s)"}
                print(f"{rec['name']:8s} {'IN ' if rec['included'] else 'out'} "
                      f"{rec.get('description', '')[:60]:60s} {rec['reason'] or ''}", flush=True)
                records.append(rec)
    dedupe(records)
    if only:
        for r in records:
            print(r["name"], "IN" if r["included"] else "out", r["reason"] or "")
        return

    src_dir, data_dir = INTERPBENCH_DIR / "source", DATA_DIR / "interpbench"
    for d in (src_dir, data_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    (src_dir / "__init__.py").write_text("")
    keys = ["name", "case", "included", "reason", "description", "vocab", "min_len", "max_len",
            "causal", "numerical_output", "n_params", "n_layers", "n_examples", "spec_inputs",
            "test_accuracy", "const_baseline", "identity_baseline"]
    for rec in records:
        if rec["included"]:
            (src_dir / f"{rec['name']}.py").write_text(rec["_source"])
    programs.INTERPBENCH_PROGRAMS.write_text(json.dumps(
        [{k: r.get(k) for k in keys} for r in records], indent=1, ensure_ascii=False) + "\n")
    programs.interpbench_records.cache_clear()
    programs._interpbench.cache_clear()
    for rec in records:
        if rec["included"]:
            for split, part in zip(("train", "val", "test"), rec["_splits"]):
                data.save(rec["name"], split, part)
    inc = [r for r in records if r["included"]]
    print(f"\n{len(inc)}/{len(records)} cases included")


if __name__ == "__main__":
    main()
