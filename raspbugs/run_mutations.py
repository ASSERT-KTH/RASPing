"""Run cosmic-ray on a benchmark's reference programs (step 1 of the generation pipeline).

For every program and mutation order, cosmic-ray generates up to 200 mutants and runs the
benchmark's oracle on each. Results go to `<root>/results/<program>/`:
    tracr_<program>_order=<k>.{toml,sqlite,jsonl}   config, session, dump (read by step 2)
    report_<program>_order=<k>.html                 cosmic-ray's HTML report

    python raspbugs/run_mutations.py                                          # RaspBugs
    python raspbugs/run_mutations.py --root tracrbench --program sorting --orders 1,2

cosmic-ray mutates the program file in place. Each program therefore runs in its own
temporary copy of `source/` and `oracle/`, so the checkout is never left mutated (e.g. if
a cluster job is killed) and programs can run in parallel. Orders of one program run one
after the other. The oracle is `oracle/test_<program>.py` if that file exists (RaspBugs),
else the parametrized `oracle/test_program.py::test_model[<program>]` (TracrBench,
InterpBench).

`--shards K` runs the mutants of each order in K parallel processes, for programs whose
mutants take hours to compile (F42). `cosmic-ray init` samples the
mutants once; each shard executes every K-th of them in its own working copy, and the results
are merged back into the order's session before it is dumped, so the outputs are the same as
with one process. Sharded orders work in `<root>/results/<program>/work_order=<k>/` instead of a
temporary directory, so a run that is killed (e.g. at the SLURM time limit) resumes where it
stopped when started again: the sampled mutants and finished results are kept, and the source
files are copied afresh (cosmic-ray may have left one mutated). The directory is deleted once
the order is done.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from multiprocessing import Pool
from pathlib import Path

import click
import toml

from sample_init import MAX_ENUMERATED, n_combinations

HERE = Path(__file__).resolve().parent
MUTATION_LIMIT = 200


def test_command(root: Path, program: str) -> str:
    if (root / "oracle" / f"test_{program}.py").exists():
        return f"pytest -s -p no:cacheprovider oracle/test_{program}.py"
    return f"pytest -s -p no:cacheprovider oracle/test_program.py::test_model[{program}]"


def config(root: Path, program: str, order: int, timeout: float) -> dict:
    return {"cosmic-ray": {
        "module-path": f"source/{program}.py",
        "timeout": timeout,
        "excluded-modules": [],
        "test-command": test_command(root, program),
        "distributor": {"name": "local"},
        # higher-order mutations (cosmic-ray fork): exactly `order` mutations per mutant
        "mutation-order": order,
        "specific-order": order,
        "mutation-limit": MUTATION_LIMIT,
        "disable-overlapping-mutations": True,
    }}


def working_copy(root: Path, program: str, work: Path) -> None:
    """The program's source and the oracle, in `work` (which cosmic-ray mutates); overwrites
    an existing copy."""
    (work / "source").mkdir(parents=True, exist_ok=True)
    for f in ["__init__.py", f"{program}.py"]:
        if (root / "source" / f).exists():
            shutil.copy(root / "source" / f, work / "source" / f)
    shutil.copytree(root / "oracle", work / "oracle", ignore=shutil.ignore_patterns("__pycache__"),
                    dirs_exist_ok=True)


def exec_sharded(root: Path, program: str, work: Path, cfg: Path, db: Path, shards: int) -> None:
    """`cosmic-ray exec` of the session `db` in `shards` parallel working copies; the results
    are written back into `db`."""
    with closing(sqlite3.connect(db)) as con:
        jobs = sorted(j for (j,) in con.execute("SELECT job_id FROM work_items"))
    # the CPUs this process may use (SLURM's allocation), not the node's (os.cpu_count())
    threads = str(max(1, len(os.sched_getaffinity(0)) // shards))
    env = {**os.environ, "OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
           "MKL_NUM_THREADS": threads}
    procs = []
    for i in range(min(shards, len(jobs))):
        sub = work / f"shard{i}"
        working_copy(root, program, sub)
        if not (sub / db.name).exists():  # else resume: cosmic-ray exec runs the pending mutants
            shutil.copy(cfg, sub / cfg.name)
            tmp = sub / f"{db.name}.tmp"
            shutil.copy(db, tmp)
            keep = set(jobs[i::shards])
            drop = [(j,) for j in jobs if j not in keep]
            with closing(sqlite3.connect(tmp)) as con, con:
                con.executemany("DELETE FROM mutation_specs WHERE job_id = ?", drop)
                con.executemany("DELETE FROM work_items WHERE job_id = ?", drop)
            tmp.rename(sub / db.name)
        log = open(sub / "exec.log", "a")
        procs.append((sub, log, subprocess.Popen(["cosmic-ray", "exec", cfg.name, db.name], cwd=sub,
                                                 stdout=log, stderr=subprocess.STDOUT, env=env)))
    failed = []
    for sub, log, proc in procs:
        if proc.wait() != 0:
            failed.append(f"{sub.name} (exit {proc.returncode}): {(sub / 'exec.log').read_text()[-2000:]}")
        log.close()
    if failed:
        raise subprocess.CalledProcessError(1, "cosmic-ray exec (sharded)", "\n".join(failed))
    # closed explicitly: an open file stops the work directory being deleted on NFS
    with closing(sqlite3.connect(db)) as con:
        con.execute("DELETE FROM work_results")  # a previous attempt may have merged some
        for sub, _, _ in procs:
            con.execute("ATTACH DATABASE ? AS shard", (str(sub / db.name),))
            con.execute("INSERT INTO work_results SELECT * FROM shard.work_results")
            con.commit()
            con.execute("DETACH DATABASE shard")
        n = con.execute("SELECT COUNT(*) FROM work_results").fetchone()[0]
    assert n == len(jobs), f"{n} results for {len(jobs)} mutants"


def run_program(args: tuple[Path, str, list[int], float, int]) -> list[str]:
    """All orders of one program, in a temporary working copy; returns error messages."""
    root, program, orders, timeout, shards = args
    out = root / "results" / program
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    with tempfile.TemporaryDirectory(prefix=f"mut_{program}_") as tmp:
        for order in orders:
            stem = f"tracr_{program}_order={order}"
            work = out / f"work_order={order}" if shards > 1 else Path(tmp) / f"order={order}"
            try:
                working_copy(root, program, work)
                cfg = work / f"{stem}.toml"
                db = work / f"{stem}.sqlite"
                if (work / "init.done").exists():
                    print(f"{program} order {order}: resuming in {work}", flush=True)
                else:
                    db.unlink(missing_ok=True)
                    cfg.write_text(toml.dumps(config(root, program, order, timeout)))
                    if n_combinations(str(work / "source" / f"{program}.py"), order) > MAX_ENUMERATED:
                        # too many combinations for the fork's enumeration (F45): same distribution
                        subprocess.run([sys.executable, str(HERE / "sample_init.py"), cfg.name, db.name,
                                        "--seed", f"{program}:{order}"], cwd=work, check=True)
                    else:
                        subprocess.run(["cosmic-ray", "init", cfg.name, db.name], cwd=work, check=True)
                    (work / "init.done").touch()
                if shards > 1:
                    exec_sharded(root, program, work, cfg, db, shards)
                else:
                    subprocess.run(["cosmic-ray", "exec", cfg.name, db.name], cwd=work, check=True)
                with open(work / f"{stem}.jsonl", "w") as f:
                    subprocess.run(["cosmic-ray", "dump", db.name], cwd=work, stdout=f, check=True)
                with open(work / f"report_{program}_order={order}.html", "w") as f:
                    subprocess.run(["cr-html", db.name], cwd=work, stdout=f, check=True)
                for name in [cfg.name, db.name, f"{stem}.jsonl", f"report_{program}_order={order}.html"]:
                    shutil.copy(work / name, out / name)
                shutil.rmtree(work)
                print(f"{program} order {order}: done", flush=True)
            except subprocess.CalledProcessError as e:
                errors.append(f"{program} order {order}: {e}")
                print(errors[-1], flush=True)
    return errors


@click.command()
@click.option("--root", default=str(HERE), show_default=True,
              help="Benchmark directory with source/ and oracle/ (raspbugs, tracrbench or interpbench)")
@click.option("--program", "only", multiple=True, help="Only these programs (default: all in source/)")
@click.option("--orders", default="1,2,3,4,5", show_default=True, help="Comma-separated mutation orders")
@click.option("--timeout", type=float, default=60.0, show_default=True, help="Oracle timeout per mutant (s)")
@click.option("--workers", type=int, default=None, help="Programs run in parallel (default: one per CPU)")
@click.option("--clean", is_flag=True, help="Delete the programs' previous results first")
@click.option("--shards", type=int, default=1, show_default=True,
              help="Parallel processes per order (each runs every K-th mutant)")
def main(root, only, orders, timeout, workers, clean, shards):
    root = Path(root).resolve()
    orders = [int(o) for o in orders.split(",")]
    names = list(only) or sorted(f.stem for f in (root / "source").glob("*.py") if f.stem != "__init__")
    if clean:
        for n in names:
            shutil.rmtree(root / "results" / n, ignore_errors=True)
    print(f"{len(names)} programs x orders {orders} in {root}")
    with Pool(workers) as pool:
        errors = [e for errs in pool.map(run_program, [(root, n, orders, timeout, shards) for n in names])
                  for e in errs]
    if errors:
        raise SystemExit("Errors:\n" + "\n".join(errors))
    print(f"All {len(names) * len(orders)} runs completed")


if __name__ == "__main__":
    main()
