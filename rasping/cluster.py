"""Submitting jobs to SLURM (via submitit), each running inside the apptainer container.

Every launcher builds a list of command lines (e.g. `python -m rasping.repair ...`)
and calls `submit(commands, name=...)`. Use `--local` (or `executor="local"`) to run
them in-process for a smoke test, and `dry_run=True` to only print them.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from rasping.config import REPO_ROOT

CONTAINER = REPO_ROOT / "container.sif"
LOG_DIR = REPO_ROOT / "submitit_logs"

#: Cluster defaults used for the v1 runs: one MIG slice (1/7 A100, 10 GB) per job.
#: Largest SLURM job array a submission uses. Berzelius rejects arrays of more than 1,000
#: tasks (MaxArraySize 1001). Its account also caps queued jobs at 5,000 (GrpSubmitJobs),
#: shared by everyone on the account, so very large launches must be fed in over time.
MAX_ARRAY_SIZE = 1000

DEFAULT_SLURM = {
    "timeout_min": 12 * 60,
    "slurm_additional_parameters": {"reservation": "1g.10gb"},
}


def container_cmd(cmd: Sequence[str], gpu: bool = True) -> list[str]:
    """Wrap a command so it runs inside the project container from the repo root."""
    # The image holds only the locked dependencies; the checkout is put on PYTHONPATH.
    return ["apptainer", "exec", *(["--nv"] if gpu else []), "--pwd", str(REPO_ROOT),
            "--env", f"PYTHONPATH={REPO_ROOT}", str(CONTAINER), *cmd]


def run_command(cmd: Sequence[str]) -> str:
    """Run one command, raising with its output on failure (executed on the worker)."""
    proc = subprocess.run(list(cmd), capture_output=True, text=True, cwd=REPO_ROOT)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {shlex.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout[-5000:]}\n--- stderr ---\n{proc.stderr[-5000:]}"
        )
    return proc.stdout[-2000:]


#: A packed job (`submit(pack=K)`) runs a queue of `PACK_QUEUE_FACTOR * K` commands with K at
#: a time under MPS, so the GPU stays loaded until the queue is nearly empty. Berzelius may
#: terminate a job whose GPU draws under 100 W on average after its first hour; one small
#: repair draws about 80-95 W, eight under MPS about 145-175 W (Dec 20, 2026 benchmarks, F54).
#: Launchers order commands so that each queue mixes programs.
PACK_QUEUE_FACTOR = 2


def _start_mps(env: dict, job: str) -> bool:
    """Start an NVIDIA MPS daemon for this job and point `env` at it, so the packed processes'
    kernels share the GPU instead of being time-sliced: 8 runs at once go 3.7x faster with it
    (F54). Its pipe directory is under /tmp, which apptainer binds into the container."""
    pipe, log = f"/tmp/mps_pipe_{job}", f"/tmp/mps_log_{job}"
    os.makedirs(pipe, exist_ok=True)
    os.makedirs(log, exist_ok=True)
    env.update(CUDA_MPS_PIPE_DIRECTORY=pipe, CUDA_MPS_LOG_DIRECTORY=log)
    ok = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env).returncode == 0
    if not ok:  # run without it (time-sliced) rather than fail
        del env["CUDA_MPS_PIPE_DIRECTORY"], env["CUDA_MPS_LOG_DIRECTORY"]
    print(f"MPS daemon {'started' if ok else 'failed to start'} ({pipe})", flush=True)
    return ok


def run_commands(cmds: Sequence[Sequence[str]], workers: int | None = None) -> str:
    """Run commands `workers` at a time on one GPU (a packed job); after all have finished,
    raise with the output of those that failed. JAX does not preallocate GPU memory here, so
    the processes can share the device. A command whose `--out` directory already holds a
    `run.json` is skipped (a requeued job does not redo finished runs). In a SLURM job, each
    command's output goes to `submitit_logs/packed/<job id>_<i>.log` (kept if the job is
    killed) and GPU power is logged every 30 s to `submitit_logs/power/<job id>.csv`."""
    from concurrent.futures import ThreadPoolExecutor

    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    job = os.environ.get("SLURM_JOB_ID")
    mps = _start_mps(env, job) if job and shutil.which("nvidia-cuda-mps-control") else False

    def one(item):
        i, cmd = item
        cmd = list(cmd)
        if "--out" in cmd and (Path(cmd[cmd.index("--out") + 1]) / "run.json").exists():
            return 0, f"skipped (finished): {shlex.join(cmd)}"
        if job:
            path = LOG_DIR / "packed" / f"{job}_{i}.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            f = open(path, "w+")
        else:
            f = tempfile.TemporaryFile(mode="w+")
        with f:  # a file, not a pipe: a full pipe blocks
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True,
                                cwd=REPO_ROOT, env=env).returncode
            f.seek(0)
            return rc, f.read()

    smi = None
    if shutil.which("nvidia-smi") and os.environ.get("SLURM_JOB_ID"):
        log = LOG_DIR / "power" / f"{os.environ['SLURM_JOB_ID']}.csv"
        log.parent.mkdir(parents=True, exist_ok=True)
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used",
                                "--format=csv,noheader", "-l", "30"], stdout=open(log, "w"),
                               stderr=subprocess.DEVNULL)
    try:
        with ThreadPoolExecutor(max_workers=workers or len(cmds)) as pool:
            results = list(pool.map(one, enumerate(cmds)))
    finally:
        if smi is not None:
            smi.terminate()
        if mps:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env)
    failed = [(c, rc, out) for c, (rc, out) in zip(cmds, results) if rc != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(cmds)} packed commands failed:\n" + "\n".join(
            f"({rc}) {shlex.join(c)}\n{out[-3000:]}" for c, rc, out in failed))
    return "\n".join(out[-500:] for _, out in results)


def submit(
    commands: Sequence[Sequence[str]],
    name: str,
    executor: str = "slurm",
    container: bool = True,
    gpu: bool = True,
    dry_run: bool = False,
    array_parallelism: int = 256,
    pack: int | None = None,
    **slurm_params,
):
    """Submit one job per command, or with `pack=K` one job per K commands, run at once on
    one full A100 (`run_commands`) instead of a MIG slice each. Returns the submitit jobs
    (or [] for a dry run)."""
    cmds = [container_cmd(c, gpu) if container else list(c) for c in commands]
    if pack is not None:
        if pack < 1:
            raise ValueError(f"pack must be >= 1, not {pack}")
        slurm_params = {**slurm_params, "gpus_per_node": 1, "slurm_additional_parameters": {}}
        size = PACK_QUEUE_FACTOR * pack
        groups = [cmds[i:i + size] for i in range(0, len(cmds), size)]
    if dry_run:
        for c in cmds:
            print(shlex.join(c))
        n = len(groups) if pack is not None else len(cmds)
        print(f"[dry run] {len(cmds)} commands in {n} jobs"
              + (f" (packed: {pack} at a time per A100)" if pack else ""))
        return []
    if not cmds:
        print("Nothing to submit")
        return []

    import submitit

    folder = LOG_DIR / name
    if executor == "local":
        ex = submitit.LocalExecutor(folder=folder)
        ex.update_parameters(timeout_min=slurm_params.get("timeout_min", 60))
    else:
        ex = submitit.AutoExecutor(folder=folder)
        params = {**DEFAULT_SLURM, **slurm_params}
        ex.update_parameters(name=name, nodes=1, slurm_array_parallelism=array_parallelism,
                             **params)
    items = groups if pack is not None else cmds
    jobs = []
    for start in range(0, len(items), MAX_ARRAY_SIZE):  # one SLURM array per chunk
        with ex.batch():
            if pack is not None:
                jobs += [ex.submit(run_commands, g, pack) for g in items[start:start + MAX_ARRAY_SIZE]]
            else:
                jobs += [ex.submit(run_command, c) for c in items[start:start + MAX_ARRAY_SIZE]]
    print(f"Submitted {len(jobs)} jobs ({name}) in {-(-len(items) // MAX_ARRAY_SIZE)} arrays"
          + (f", {len(cmds)} commands, {pack} at a time per A100" if pack is not None else "")
          + f"; logs in {folder}")
    return jobs


def add_cli_options(f):
    """Click options shared by all launchers."""
    import click

    for opt in reversed([
        click.option("--dry-run", is_flag=True, help="Print the commands, submit nothing"),
        click.option("--local", is_flag=True, help="Run with submitit's LocalExecutor"),
        click.option("--no-container", is_flag=True, help="Run commands outside apptainer"),
        click.option("--limit", type=int, default=None, help="Submit at most this many commands"),
        click.option("--pack", type=int, default=None,
                     help="Run this many commands at once per full A100 instead of one per MIG slice"),
    ]):
        f = opt(f)
    return f


def submit_from_cli(commands, name, dry_run, local, no_container, limit, pack=None, **kw):
    commands = list(commands)[:limit] if limit else list(commands)
    return submit(commands, name, executor="local" if local else "slurm",
                  container=not no_container, dry_run=dry_run, pack=pack, **kw)


def pending(run_dirs: Sequence[Path]) -> list[Path]:
    """Run directories that do not have a finished run.json yet (for resubmission)."""
    return [d for d in run_dirs if not (Path(d) / "run.json").exists()]
