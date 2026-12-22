"""Aggregate cosmic-ray outputs into a benchmark manifest (step 2 of the pipeline).

Step 1, `run_mutations.py`, writes `<root>/results/<program>/tracr_<program>_order=<k>.jsonl`:
one line per mutant with the mutation and the oracle's pytest output. This script
re-applies each diff to the reference source, labels the mutant from the oracle output
and writes, for the benchmark in `<root>` (raspbugs, tracrbench or interpbench):

    <root>/<root>.jsonl.gz  the benchmark: buggy mutants whose compiled output vocabulary can
                            represent the specification's outputs (F6), with source, diff, ...
                            Within a program, mutants with the same source are one mutant: the
                            lowest order, then the smallest job_id, is the candidate (F59).
                            TracrBench and InterpBench: at most `mutants_per_program` distinct
                            mutants per program (`config`), stratified by mutation order
    <root>/mutants.csv.gz   every mutant with its status, `representable`, `duplicate_of` and
                            `selected`

    python raspbugs/build_manifest.py [--root raspbugs] [--results-dir <root>/results]
"""

from __future__ import annotations

import gzip
import json
import subprocess
import tempfile
from pathlib import Path

import click
import pandas as pd

HERE = Path(__file__).resolve().parent

#: Oracle outputs that mean the mutation itself is broken (v1 rules; the line numbers
#: refer to assertions in the v1 sources).
FAILED_MUTATION_MARKERS = [
    "SyntaxError", "TypeError", "AttributeError", "IndexError",
    "rasp.py:388: AssertionError",
]


def apply_diff(source: str, diff: str) -> str:
    if "@@" not in diff:  # mutations that cancel out (e.g. - -> % -> -): a header, no hunks (F38)
        return source
    with tempfile.TemporaryDirectory() as tmp:
        src, patch = Path(tmp) / "src.py", Path(tmp) / "diff.patch"
        src.write_text(source)
        patch.write_text(diff)
        subprocess.run(["patch", "-F", "3", str(src), str(patch)], capture_output=True, check=True)
        return src.read_text()


def label(result: dict) -> dict:
    """Status of a mutant from the oracle's pytest output (v1 rules)."""
    if result.get("output") is None:
        return {"status": "UNKNOWN_FAILURE"}
    out = result["output"].split("=" * 35 + " FAILURES " + "=" * 35)[0]
    if any(m in out for m in FAILED_MUTATION_MARKERS):
        return {"status": "FAILED_MUTATION"}
    if "timeout" in out:
        return {"status": "TIMEOUT"}
    if "UNCOMPILABLE MODEL" in out:
        return {"status": "UNCOMPILABLE_MODEL"}
    if "MODEL IS NOT BUGGY" in out:
        return {"status": "CORRECT_MODEL"}
    if "Accuracy: " in out:
        rec = {"status": "BUGGY_MODEL", "accuracy": float(out.split("Accuracy: ")[1].split("\n")[0])}
        if "REPRESENTABLE: " in out:  # TracrBench's oracle checks it while the model is compiled
            rec["oracle_representable"] = out.split("REPRESENTABLE: ")[1].split("\n")[0].strip() == "True"
        return rec
    if "ERROR at setup of test_model" in out:
        # Building the mutated program raised an error the v1 markers don't list (e.g. a
        # ValueError from a slice step mutated to 0, F41). Checked last, so no label that
        # the v1 rules give changes.
        return {"status": "FAILED_MUTATION"}
    raise ValueError(f"Unknown oracle output: {out[:500]}")


def is_representable(program: str, source: str) -> bool:
    from rasping import data, programs
    from rasping.model import compile_program

    return not data.unrepresentable_outputs(program, compile_program(programs.get(program).name, source))


def iter_mutants(root: Path, results_dir: Path):
    for f in sorted(results_dir.glob("**/tracr_*.jsonl")):
        program = f.parent.name
        if not (root / "source" / f"{program}.py").exists():
            print(f"skipping {f.relative_to(results_dir)}: {program} is not a benchmark program")
            continue
        reference = (root / "source" / f"{program}.py").read_text()
        for line in f.read_text().splitlines():
            mutation, result = json.loads(line)
            diff = result.get("diff")
            yield {
                "job_id": mutation["job_id"],
                "program": program,
                "mutation_order": len(mutation["mutations"]),
                "operators": [m["operator_name"].replace("operators/", "") for m in mutation["mutations"]],
                "diff": diff,
                "source": apply_diff(reference, diff) if diff is not None else None,
                "mutations": mutation["mutations"],
                **{{"accuracy": "oracle_accuracy_50"}.get(k, k): v for k, v in label(result).items()},
            }


def distinct(rows: list[dict]) -> None:
    """Mark candidates (representable mutants) that repeat another candidate's program and
    source (`duplicate_of`: the kept one, the lowest mutation order, then the smallest job_id;
    F59). Within a program, mutants that are the same symbolic program are one mutant."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        r["duplicate_of"] = None
        if r["representable"]:
            groups.setdefault((r["program"], r["source"]), []).append(r)
    for g in groups.values():
        keep = min(g, key=lambda r: (r["mutation_order"], r["job_id"]))
        for r in g:
            if r is not keep:
                r["duplicate_of"] = keep["job_id"]


def select(rows: list[dict], name: str) -> None:
    """Mark the benchmark's mutants (`selected`) among distinct candidates (`distinct`, F59):
    all of them for RaspBugs; for TracrBench and InterpBench at most `mutants_per_program` per
    program, stratified by mutation order."""
    from rasping.benchmarks import stratified_ids
    from rasping.config import INTERPBENCH, TRACRBENCH

    distinct(rows)
    for r in rows:
        r["selected"] = r["representable"] and r["duplicate_of"] is None
    rules = {"tracrbench": TRACRBENCH, "interpbench": INTERPBENCH}.get(name)
    if rules is None:
        return
    for program in sorted({r["program"] for r in rows}):
        cands = [(r["job_id"], r["mutation_order"]) for r in rows
                 if r["program"] == program and r["representable"] and r["duplicate_of"] is None]
        keep = set(stratified_ids(cands, rules.mutants_per_program, rules.sample_seed))
        for r in rows:
            if r["program"] == program:
                r["selected"] = r["job_id"] in keep


@click.command()
@click.option("--root", default=str(HERE), show_default=True, help="Benchmark directory")
@click.option("--results-dir", default=None, help="cosmic-ray outputs (default: <root>/results)")
def main(root, results_dir):
    root = Path(root).resolve()
    rows = list(iter_mutants(root, Path(results_dir) if results_dir else root / "results"))
    for r in rows:
        from_oracle = r.pop("oracle_representable", None)  # TracrBench; RaspBugs: compile here
        r["representable"] = r["status"] == "BUGGY_MODEL" and (
            from_oracle if from_oracle is not None else is_representable(r["program"], r["source"]))
    select(rows, root.name)
    benchmark = [r for r in rows if r["selected"]]
    with gzip.GzipFile(root / f"{root.name}.jsonl.gz", "wb", mtime=0) as f:
        for r in benchmark:
            f.write((json.dumps({k: r.get(k) for k in (
                "job_id", "program", "mutation_order", "operators", "oracle_accuracy_50",
                "diff", "source", "mutations")}) + "\n").encode())
    table = pd.DataFrame([{k: r.get(k) for k in ("job_id", "program", "mutation_order", "status",
                                                  "oracle_accuracy_50", "representable", "duplicate_of",
                                                  "selected")}
                          for r in rows])
    table["operators"] = [";".join(r["operators"]) for r in rows]
    table.to_csv(root / "mutants.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(table["status"].value_counts().to_string())
    print(f"buggy and representable: {int(table['representable'].sum())}; "
          f"benchmark: {len(benchmark)} mutants")


if __name__ == "__main__":
    main()
