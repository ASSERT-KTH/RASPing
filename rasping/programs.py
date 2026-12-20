"""Registry of the base RASP programs of both benchmarks.

Each program has a canonical name (`most_freq`, ...), the file prefix of its
specification in `data/` (historically `most-freq` for most_freq), an input
vocabulary, and a factory that builds the RASP SOp from a module containing the
program's source (the reference source in `<benchmark>/source/` or a mutant's source).

RaspBugs programs (`config.PROGRAMS`) are defined here. TracrBench programs are read from
`tracrbench/programs.json` (written by `tracrbench/import_programs.py`); only the
included ones are registered (`tracrbench_programs()`). Their specifications live in
`data/tracrbench/` and are generated from TracrBench's ground-truth functions.

InterpBench programs (`interpbench_programs()`, `config.INTERPBENCH`) are read from
`interpbench/programs.json` (written by `interpbench/import_programs.py`). Each keeps its
authors' domain (vocabulary, maximum length, causal attention); its source's entry point is
`make_program()`, and its specifications (`data/interpbench/`) come from `rasp.evaluate`.
Positions whose output is None are not scored.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Callable

from tracr.rasp import rasp

from rasping.config import (
    INTERPBENCH,
    INTERPBENCH_DIR,
    MAX_LEN,
    MLP_EXACTNESS,
    RASPBUGS_DIR,
    TRACRBENCH,
    TRACRBENCH_DIR,
)

SOURCE_DIR = RASPBUGS_DIR / "source"
#: TracrBench programs: one record per program of eval_data.json, included or not.
TRACRBENCH_PROGRAMS = TRACRBENCH_DIR / "programs.json"
#: Prepended to every TracrBench program, as TracrBench's own pipeline does.
TRACRBENCH_HEADER = "from tracr.rasp import rasp\n\n"
#: InterpBench programs: one record per case, included or not.
INTERPBENCH_PROGRAMS = INTERPBENCH_DIR / "programs.json"


@dataclass(frozen=True)
class Program:
    name: str
    data_name: str
    vocab: tuple
    _factory: Callable[[ModuleType, int, tuple], rasp.SOp]
    benchmark: str = "raspbugs"
    mlp_exactness: float = MLP_EXACTNESS
    #: TracrBench: ground truth on a raw input list (a list, or one value for every position)
    ground_truth: Callable[[list], object] | None = None
    #: Maximum input length (BOS excluded) of the specification and the compiled model
    max_len: int = MAX_LEN
    #: Compile with causal attention (InterpBench cases whose authors compile them causally)
    causal: bool = False

    def build(self, module: ModuleType, max_len: int | None = None) -> rasp.SOp:
        """Build the SOp from a module that defines this program's `make_*` function."""
        return self._factory(module, self.max_len if max_len is None else max_len, self.vocab)

    @property
    def source_path(self) -> Path:
        root = {"raspbugs": RASPBUGS_DIR, "tracrbench": TRACRBENCH_DIR,
                "interpbench": INTERPBENCH_DIR}[self.benchmark]
        return root / "source" / f"{self.name}.py"

    def data_file(self, split: str) -> str:
        """Specification file of a split, relative to the data directory."""
        if self.benchmark == "raspbugs":
            return f"{self.data_name}_{split}.jsonl"
        return f"{self.benchmark}/{self.data_name}_{split}.jsonl.gz"

    def target(self, inputs: list) -> list:
        """TracrBench: the ground-truth output sequence for `inputs` (no BOS)."""
        y = self.ground_truth(list(inputs))
        return list(y) if isinstance(y, (list, tuple)) else [y] * len(inputs)


_PROGRAMS = {
    "hist": Program("hist", "hist", ("a", "b", "c", "d"), lambda m, n, v: m.make_hist()),
    "sort": Program(
        "sort",
        "sort",
        # 0 is excluded: compiled sort fails on some inputs when 0 is in the vocabulary
        (1, 2, 3, 4, 5, 6),
        lambda m, n, v: m.make_sort(rasp.tokens, rasp.tokens, max_seq_len=n, min_key=min(v)),
    ),
    "reverse": Program(
        "reverse", "reverse", ("a", "b", "c", "d", "e"), lambda m, n, v: m.make_reverse(rasp.tokens)
    ),
    "most_freq": Program(
        "most_freq", "most-freq", (1, 2, 3, 4, 5), lambda m, n, v: m.make_sort_freq(n)
    ),
}

#: Historical names still found in data files and old result records.
ALIASES = {p.data_name: p.name for p in _PROGRAMS.values()}

def _ground_truth(source: str) -> Callable[[list], object]:
    ns: dict = {}
    exec(source, ns)
    return ns["fun"]


@lru_cache(maxsize=1)
def tracrbench_records() -> tuple[dict, ...]:
    """Every TracrBench program record (included or not), from `tracrbench/programs.json`."""
    if not TRACRBENCH_PROGRAMS.exists():
        return ()
    return tuple(json.loads(TRACRBENCH_PROGRAMS.read_text()))


@lru_cache(maxsize=1)
def _tracrbench() -> dict[str, Program]:
    out = {}
    for r in tracrbench_records():
        if not r["included"]:
            continue
        assert r["name"] not in _PROGRAMS, \
            f"TracrBench program {r['name']} shadows another benchmark's program"
        entry = r["entry"]
        out[r["name"]] = Program(
            r["name"], r["name"], TRACRBENCH.vocab, lambda m, n, v, entry=entry: getattr(m, entry)(),
            benchmark="tracrbench", mlp_exactness=TRACRBENCH.mlp_exactness,
            ground_truth=_ground_truth(r["ground_truth"]))
    return out


@lru_cache(maxsize=1)
def interpbench_records() -> tuple[dict, ...]:
    """Every InterpBench case record (included or not), from `interpbench/programs.json`."""
    if not INTERPBENCH_PROGRAMS.exists():
        return ()
    return tuple(json.loads(INTERPBENCH_PROGRAMS.read_text()))


@lru_cache(maxsize=1)
def _interpbench() -> dict[str, Program]:
    out = {}
    for r in interpbench_records():
        if not r["included"]:
            continue
        assert r["name"] not in _PROGRAMS and r["name"] not in _tracrbench(), \
            f"InterpBench program {r['name']} shadows another program"
        out[r["name"]] = Program(
            r["name"], r["name"], tuple(r["vocab"]), lambda m, n, v: m.make_program(),
            benchmark="interpbench", mlp_exactness=INTERPBENCH.mlp_exactness,
            max_len=r["max_len"], causal=r["causal"])
    return out


def canonical(name: str) -> str:
    """Map any historical program name (e.g. `most-freq`) to the canonical one."""
    name = ALIASES.get(name, name)
    if name not in _PROGRAMS and name not in _tracrbench() and name not in _interpbench():
        raise KeyError(f"Unknown program {name!r}; known: {sorted(_PROGRAMS)}, "
                       f"{len(_tracrbench())} TracrBench and "
                       f"{len(_interpbench())} InterpBench programs")
    return name


def get(name: str | Program) -> Program:
    if isinstance(name, Program):  # e.g. a TracrBench program being imported
        return name
    name = canonical(name)
    for registry in (_PROGRAMS, _interpbench()):
        if name in registry:
            return registry[name]
    return _tracrbench()[name]


def all_programs() -> list[Program]:
    """The RaspBugs programs (see `tracrbench_programs` for the others)."""
    return list(_PROGRAMS.values())


def tracrbench_programs() -> list[Program]:
    """The included TracrBench programs, sorted by name."""
    return [p for _, p in sorted(_tracrbench().items())]


def interpbench_programs() -> list[Program]:
    """The included InterpBench programs, sorted by name."""
    return [p for _, p in sorted(_interpbench().items())]


def canonical_source(source: str) -> str:
    """`source` with names, comments and docstrings abstracted away (TracrBench rule 4).

    Variables, functions, arguments and `.named("...")` labels are renamed in order of first
    use; attribute names (`rasp.Select`, `Comparison.EQ`) and all other constants are kept.
    Two programs with the same canonical source compile to the same circuit and have the
    same mutants.
    """

    class Canon(ast.NodeTransformer):
        def __init__(self):
            self.names: dict[str, str] = {}

        def rename(self, name: str) -> str:
            return self.names.setdefault(name, f"v{len(self.names)}")

        def visit_Name(self, node):
            node.id = self.rename(node.id)
            return node

        def visit_arg(self, node):
            node.arg, node.annotation = self.rename(node.arg), None
            return node

        def visit_FunctionDef(self, node):
            node.name, node.returns = self.rename(node.name), None
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:] or [ast.Pass()]
            node.body = body
            return self.generic_visit(node)

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "named" and node.args \
                    and isinstance(node.args[0], ast.Constant):
                node.args[0] = ast.Constant(self.rename("label:" + str(node.args[0].value)))
            return node

    return ast.dump(Canon().visit(ast.parse(source)))


def module_from_source(source: str, module_name: str | None = None) -> ModuleType:
    """Execute RASP program source code as a fresh module."""
    if module_name is None:
        module_name = "rasp_src_" + hashlib.sha1(source.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    exec(source, module.__dict__)
    return module


def build_sop(source: str, program: str, max_len: int | None = None,
              module_name: str | None = None) -> rasp.SOp:
    """Build the RASP SOp of `program` from (possibly mutated) source code (at the program's
    maximum length by default)."""
    return get(program).build(module_from_source(source, module_name), max_len)


def reference_source(program: str) -> str:
    return get(program).source_path.read_text()
