"""The mutant benchmarks and their manifests.

A benchmark is a manifest (`<dir>/<name>.jsonl.gz`, one record per mutant: job_id, program,
mutation_order, operators, source, diff, oracle accuracy) plus an architecture index
(`<dir>/architectures.csv`). Both are produced by the generation pipelines in `raspbugs/`
and `tracrbench/` (see their READMEs).

    RASPBUGS     mutants of hist, most_freq, reverse and sort (`rasping.raspbugs`)
    TRACRBENCH   mutants of the included TracrBench programs (`rasping.tracrbench`)
    INTERPBENCH  mutants of the included InterpBench programs (`interpbench/`)

Distinct mutants (F59). Within a program, mutants with the same source are one mutant; the
generation pipeline keeps the one with the lowest mutation order, then the smallest job_id,
before it selects the benchmark (`raspbugs/build_manifest.py`): RaspBugs 805, TracrBench
1,142, InterpBench 326 mutants. The manifests as they were before that rule stay readable
(`<name>_pre_f59.jsonl.gz`, `history=True`, `get`) for runs and samples made before it.

Job ids are unique across benchmarks; `get_mutant(job_id)` finds a mutant in any of them.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from rasping import programs
from rasping.config import INTERPBENCH_DIR, RASPBUGS_DIR, TRACRBENCH_DIR

if TYPE_CHECKING:
    from rasping.model import Model


@dataclass(frozen=True)
class Mutant:
    job_id: str
    program: str
    mutation_order: int
    operators: tuple
    source: str
    diff: str
    oracle_accuracy_50: float | None = None
    mutations: list = field(default_factory=list, compare=False, hash=False)
    benchmark: str = "raspbugs"

    def compile(self, max_len: int | None = None, **sharpness) -> Model:
        """Compile this mutant into a Transformer (`Model`).

        `sharpness` (`mlp_exactness`, `softmax_coldness`) is passed to `Model`; the defaults
        (the program's `mlp_exactness`, Tracr's coldness) compile the program exactly.
        """
        from rasping.model import Model

        p = programs.get(self.program)
        max_len = p.max_len if max_len is None else max_len
        sop = programs.build_sop(self.source, p.name, max_len, f"mutation_{p.name}_{self.job_id}")
        return Model(sop, p.vocab, max_len, p.name, causal=p.causal,
                     **{"mlp_exactness": p.mlp_exactness, **sharpness})


class Benchmark:
    def __init__(self, name: str, root: Path):
        self.name = name
        self.manifest = root / f"{name}.jsonl.gz"
        #: The manifest as it was before the distinct-mutant rule (F59), read-only: it lets runs,
        #: pilots and samples made before the rule find their mutants (`get`, `history=True`).
        self.history = root / f"{name}_pre_f59.jsonl.gz"
        #: Development mutants (F63), read-only: buggy, representable, distinct candidates the
        #: benchmark did not select, for method development away from the evaluation mutants.
        #: `get` finds them; `mutants()` never lists them (`dev_mutants` does).
        self.dev = root / f"{name}_dev.jsonl.gz"
        self.architectures_path = root / "architectures.csv"

    def __repr__(self):
        return f"Benchmark({self.name!r}, {len(self._mutants)} mutants)"

    def _load(self, path: Path) -> dict[str, Mutant]:
        out = {}
        if not path.exists():
            return out
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                out[r["job_id"]] = Mutant(
                    job_id=r["job_id"],
                    program=programs.canonical(r["program"]),
                    mutation_order=int(r["mutation_order"]),
                    operators=tuple(r["operators"]),
                    source=r["source"],
                    diff=r["diff"],
                    oracle_accuracy_50=r.get("oracle_accuracy_50"),
                    mutations=r.get("mutations") or [],
                    benchmark=self.name,
                )
        return out

    @cached_property
    def _mutants(self) -> dict[str, Mutant]:
        return self._load(self.manifest)

    @cached_property
    def _history(self) -> dict[str, Mutant]:
        return self._load(self.history)

    @cached_property
    def _dev(self) -> dict[str, Mutant]:
        return self._load(self.dev)

    def dev_mutants(self, program: str | None = None) -> list[Mutant]:
        """The development mutants (F63), sorted by (program, job_id)."""
        ms = [m for m in self._dev.values() if program is None or m.program == programs.canonical(program)]
        return sorted(ms, key=lambda m: (m.program, m.job_id))

    @cached_property
    def _by_source(self) -> dict[tuple[str, str], str]:
        return {(m.program, m.source): m.job_id for m in self._mutants.values()}

    def in_benchmark(self, job_id: str) -> bool:
        """Whether `job_id` is one of the benchmark's mutants (not only a pre-F59 record)."""
        return job_id in self._mutants

    def duplicate_of(self, job_id: str) -> str | None:
        """For a pre-F59 record that is not in the benchmark: the benchmark mutant with its
        program and source (the same mutant, F59), if any. None for benchmark mutants and for
        records whose source the benchmark does not have. KeyError for unknown ids."""
        if job_id in self._mutants or (job_id in self._dev and job_id not in self._history):
            return None  # a benchmark mutant, or a development mutant (F63)
        m = self._history[job_id]
        return self._by_source.get((m.program, m.source))

    def mutants(self, program: str | None = None, sort: bool = True,
                history: bool = False) -> list[Mutant]:
        """The benchmark's mutants (optionally of one program), all distinct (F59); with
        `history=True`, the manifest records as they were before that rule.

        Sorted by (program, job_id), or in manifest order (the order the generation
        pipeline produced them) with `sort=False`.
        """
        ms = list((self._history if history else self._mutants).values())
        if program is not None:
            ms = [m for m in ms if m.program == programs.canonical(program)]
        return sorted(ms, key=lambda m: (m.program, m.job_id)) if sort else ms

    def programs(self) -> list[str]:
        return sorted({m.program for m in self._mutants.values()})

    def get(self, job_id: str) -> Mutant:
        """A benchmark mutant, a pre-F59 record (see `in_benchmark`) or a development mutant."""
        for d in (self._mutants, self._history, self._dev):
            if job_id in d:
                return d[job_id]
        raise KeyError(job_id)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._mutants or job_id in self._history or job_id in self._dev

    def stratified_sample(self, program: str, n: int, seed: int = 0, history: bool = False) -> list[str]:
        """`n` job_ids of `program`, stratified by mutation order (manifest order, seeded).

        See `stratified_ids`; this is the selection rule of the v1 init control (20 per
        program, seed 0). Samples drawn before the distinct-mutant rule (F59: the v1 init
        control, the v2 init pilot and the baseline budget calibration on its sample)
        reproduce with `history=True`.
        """
        ms = self.mutants(program=program, sort=False, history=history)
        return stratified_ids([(m.job_id, m.mutation_order) for m in ms], n, seed)

    def architectures(self):
        """DataFrame: job_id, program, mutation_order, n_params, n_layers, signature."""
        import pandas as pd

        return pd.read_csv(self.architectures_path)

    def shape_twins(self, job_id: str, same_program: bool = True, history: bool = False) -> list[str]:
        """Other mutants whose compiled parameters have exactly the same names and shapes:
        benchmark mutants other than `job_id` itself under another id (same program and
        source, F59); with `history=True`, any indexed record (the pre-F59 draw)."""
        t = self.architectures()
        row = t.loc[t["job_id"] == job_id].iloc[0]
        hit = (t["signature"] == row["signature"]) & (t["job_id"] != job_id)
        if same_program:
            hit &= t["program"] == row["program"]
        out = sorted(t.loc[hit, "job_id"])
        if history:
            return out
        me = self.get(job_id)
        return [j for j in out if self.in_benchmark(j)
                and (self.get(j).program, self.get(j).source) != (me.program, me.source)]


def stratified_ids(items: list[tuple[str, int]], n: int, seed: int = 0) -> list[str]:
    """`n` ids from `(id, mutation_order)` pairs (in a fixed order), stratified by order.

    n // (number of orders) per order (fewer if an order has fewer), drawn with
    `default_rng(seed)`, then topped up at random from the rest.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    orders = sorted({o for _, o in items})
    per_order = max(1, n // len(orders)) if orders else 0
    selected = []
    for o in orders:
        cands = [j for j, oo in items if oo == o]
        selected.extend(rng.choice(cands, size=min(per_order, len(cands)), replace=False))
    if len(selected) < n:  # top up from the remainder
        chosen = set(selected)
        rest = [j for j, _ in items if j not in chosen]
        if rest:
            selected.extend(rng.choice(rest, size=min(n - len(selected), len(rest)), replace=False))
    return [str(j) for j in selected[:n]]


RASPBUGS = Benchmark("raspbugs", RASPBUGS_DIR)
TRACRBENCH = Benchmark("tracrbench", TRACRBENCH_DIR)
INTERPBENCH = Benchmark("interpbench", INTERPBENCH_DIR)
BENCHMARKS = {b.name: b for b in (RASPBUGS, TRACRBENCH, INTERPBENCH)}

#: Experiment (directory under runs/ and results/<version>/) of gradient-based repair on
#: each benchmark: `experiments/main_repair/launch.py --benchmark <name>`.
REPAIR_EXPERIMENT = {"raspbugs": "main_repair", "tracrbench": "tracrbench_repair",
                     "interpbench": "interpbench_repair"}


#: Prefix of a reference program's pseudo-mutant id, `reference:<program>` (controls, F51).
REFERENCE = "reference:"


def reference_mutant(program: str) -> Mutant:
    """A correct program as a mutant with no mutation (order 0): its reference source."""
    p = programs.get(program)
    return Mutant(f"{REFERENCE}{p.name}", p.name, 0, (), programs.reference_source(p.name), "",
                  benchmark=p.benchmark)


def get_mutant(job_id: str) -> Mutant:
    """A mutant of any benchmark, or `reference:<program>` (`reference_mutant`)."""
    if job_id.startswith(REFERENCE):
        return reference_mutant(job_id[len(REFERENCE):])
    for b in BENCHMARKS.values():
        if job_id in b:
            return b.get(job_id)
    raise KeyError(f"{job_id} is in no benchmark")
