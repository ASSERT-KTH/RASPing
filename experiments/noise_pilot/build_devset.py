"""Build the development mutants of the noise pilot (`config.NoisePilot`, F63).

For each benchmark program in `NOISE_PILOT.programs`, from `<root>/mutants.csv.gz` (in its
order): buggy, representable, distinct (F59) candidates that no benchmark selected, minus any
whose duplicate group holds a record of the current or the pre-F59 manifest (those were run in
pilots, tuning or the untuned runs). Then `n_per_program`, stratified by mutation order
(`stratified_ids`, seed `sample_seed`). Their sources come from the cosmic-ray outputs
(`--results-dir`, as `raspbugs/build_manifest.py` reads them), checked again against every
manifest source. Writes `<root>/<name>_dev.jsonl.gz`, which `Benchmark.get` reads.

    python experiments/noise_pilot/build_devset.py \\
        --results-dir tracrbench=../RASPing-tb/tracrbench/results \\
        --results-dir interpbench=../RASPing-ib/interpbench/results
"""

import gzip
import importlib.util
import json
from pathlib import Path

import click
import pandas as pd

from rasping.benchmarks import BENCHMARKS, stratified_ids
from rasping.config import NOISE_PILOT, REPO_ROOT

_spec = importlib.util.spec_from_file_location("build_manifest", REPO_ROOT / "raspbugs/build_manifest.py")
build_manifest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_manifest)

FIELDS = ("job_id", "program", "mutation_order", "operators", "oracle_accuracy_50", "diff", "source", "mutations")


def candidates(table: pd.DataFrame, used_ids: set[str]) -> pd.DataFrame:
    """Fresh candidates: buggy, representable, kept by the distinct rule, not selected, and with
    no record of their duplicate group in `used_ids`."""
    group = table["duplicate_of"].fillna(table["job_id"])
    used_groups = set(group[table["job_id"].isin(used_ids)])
    fresh = (table["status"].eq("BUGGY_MODEL") & table["representable"].astype(bool)
             & table["duplicate_of"].isna() & ~table["selected"].astype(bool) & ~table["job_id"].isin(used_groups))
    return table[fresh]


def pick(table: pd.DataFrame, used_ids: set[str], program: str, design=NOISE_PILOT) -> list[str]:
    c = candidates(table, used_ids)
    c = c[c["program"] == program]
    return stratified_ids(list(zip(c["job_id"], c["mutation_order"])), design.n_per_program, design.sample_seed)


@click.command()
@click.option("--results-dir", "results_dirs", multiple=True, required=True,
              help="<benchmark>=<cosmic-ray results directory>")
def main(results_dirs):
    dirs = dict(r.split("=", 1) for r in results_dirs)
    for name in sorted({b for b, _ in NOISE_PILOT.programs}):
        bench = BENCHMARKS[name]
        root = bench.manifest.parent
        table = pd.read_csv(root / "mutants.csv.gz")
        manifest = bench.mutants() + bench.mutants(history=True)
        used_ids = {m.job_id for m in manifest}
        used_sources = {(m.program, m.source) for m in manifest}
        progs = [p for b, p in NOISE_PILOT.programs if b == name]
        chosen = {j: p for p in progs for j in pick(table, used_ids, p)}
        rows = {}
        for f in sorted(Path(dirs[name]).glob("*/tracr_*.jsonl")):
            if f.parent.name not in progs:
                continue
            reference = (root / "source" / f"{f.parent.name}.py").read_text()
            for line in f.read_text().splitlines():
                mutation, result = json.loads(line)
                if mutation["job_id"] in chosen:
                    diff = result.get("diff")
                    rows[mutation["job_id"]] = {
                        "job_id": mutation["job_id"], "program": f.parent.name,
                        "mutation_order": len(mutation["mutations"]),
                        "operators": [m["operator_name"].replace("operators/", "") for m in mutation["mutations"]],
                        "oracle_accuracy_50": build_manifest.label(result).get("accuracy"),
                        "diff": diff, "source": build_manifest.apply_diff(reference, diff),
                        "mutations": mutation["mutations"]}
        missing = set(chosen) - set(rows)
        assert not missing, f"{name}: no cosmic-ray record for {sorted(missing)[:5]}"
        clash = [j for j, r in rows.items() if (r["program"], r["source"]) in used_sources]
        assert not clash, f"{name}: dev mutants equal to a manifest record: {clash}"
        for j, r in rows.items():  # same mutant as the candidate table says
            t = table.set_index("job_id").loc[j]
            assert (r["program"], r["mutation_order"]) == (t["program"], t["mutation_order"]), j
        out = root / f"{name}_dev.jsonl.gz"
        with gzip.open(out, "wt") as f:
            for j in sorted(rows, key=lambda j: (rows[j]["program"], j)):
                f.write(json.dumps({k: rows[j][k] for k in FIELDS}) + "\n")
        print(f"{name}: {len(rows)} dev mutants of {len(progs)} programs -> {out}")


if __name__ == "__main__":
    main()
