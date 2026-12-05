"""Run any pipeline script on a Modal cloud GPU instead of this laptop (T-008, D-017).

    uv run --group remote modal run scripts/modal_app.py::main \
        --cmd "scripts/run_behavior.py --config configs/runs/exp1_main_val_2b-base.yaml"
    uv run --group remote modal run scripts/modal_app.py::main --cpu \
        --cmd "scripts/run_exp2_h2.py --run results/<run>"
    uv run --group remote modal run scripts/modal_app.py::pull     # outputs of --detach runs

Long jobs: `modal run` keeps a client on the laptop, and when that client loses its connection
(wifi drop, sleep) Modal cancels the job, even with --detach. Deploy once and submit instead;
the job then runs on Modal with no client attached, and `::pull` fetches the outputs later:

    uv run --group remote modal deploy scripts/modal_app.py
    uv run --group remote modal run scripts/modal_app.py::submit --cpu --cmd "scripts/<x>.py ..."
    uv run --group remote modal run scripts/modal_app.py::submit --cpu --long \
        --cmd "scripts/run_exp2_h2.py ..."        # hours: 16 cores, non-preemptible

The deployed app holds the code as it was at deploy time: redeploy after changing code. Two
guards (2026-12-02 review): `modal deploy` refuses a dirty tree (runs would record dirty: true
and a pre-registered test run would not count), and writes the deployed commit to
results/.modal_deploy.json; `submit` refuses when the local HEAD is not that commit (new commits
since the deploy would otherwise run on stale code). NEURO240_ALLOW_DIRTY=1 overrides both (smoke
tests only).

`make remote CMD="..."`, `make remote-cpu CMD="..."` and `make remote-pull` wrap these.

Each launch uploads the local working tree (src/, scripts/, configs/, data/items/, data/prompts/,
data/external/)
into an image built from uv.lock, then runs `python <cmd>` in /repo. Outputs persist on volumes:

- results/    -> volume neuro240-results, pulled back to results/ after every run
- data/cache/ -> volume neuro240-cache (activation caches stay remote: run their analysis
                 here with --cpu, or fetch one with `modal volume get neuro240-cache <path>`)
- HF_HOME     -> volume neuro240-hf (model weights and lenses, downloaded once)

Files a run writes anywhere else in the tree (e.g. data/items/knowledge_<model>.parquet) are
copied to the results volume under _tree/ and restored to their own paths by the pull.

The container has no .git, so the local commit and dirty flag (`io.local_git_state`) are baked
into the image as ICL_GIT_COMMIT and ICL_GIT_DIRTY when it is defined, which `io.git_state`
reads. The image is defined at launch for `modal run` and at deploy time for `modal deploy`, so a
submitted job records the state of the code it actually runs (review A6).

GPU type: NEURO240_GPU (default A10G, the GPU of every main-model run so far: keep it for runs
that feed the same analysis, D-017); `--large`
runs on NEURO240_GPU_LARGE (default A100-80GB) for Qwen3.5-9B-Base in float32; cores of
the CPU container: NEURO240_CPU (default 8, preemptible: short analyses, which simply rerun if
preempted); `--cpu --long` runs on NEURO240_CPU_LONG cores (default 16), non-preemptible, for
jobs of hours such as H2 (Modal bills non-preemptible CPU and memory at 3x, and CPU used above the
reservation as used, so the long function is kept for the jobs that need it; 2026-11-30).
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import modal
from modal.types import FileEntryType

REPO = Path(__file__).resolve().parents[1]
REMOTE_REPO = Path("/repo")
GPU = os.environ.get("NEURO240_GPU", "A10G")
# --large: Qwen3.5-9B-Base in float32 is ~36 GB of weights, which needs an 80 GB card and a
# host big enough to hold the weights while they load (T-051)
GPU_LARGE = os.environ.get("NEURO240_GPU_LARGE", "A100-80GB")
GPU_CPUS = 4  # CPU cores reserved next to the GPU
CPU = int(os.environ.get("NEURO240_CPU", "8"))  # cores for run_cpu (analysis on caches)
# Long CPU analyses were preempted repeatedly and restarted from scratch, so they run on
# run_cpu_long, which is non-preemptible (billed at 3x); run_cpu stays preemptible and cheap.
CPU_LONG = int(os.environ.get("NEURO240_CPU_LONG", "16"))
TIMEOUT = 6 * 3600
TREE = "_tree"  # results-volume dir for files written outside results/ and data/cache/
PULL_STATE = REPO / "results" / ".modal_pull.json"  # volume path -> mtime at the last pull
UPLOAD = ["src", "scripts", "configs", "data/items", "data/prompts", "data/external"]
DEPLOY_STATE = REPO / "results" / ".modal_deploy.json"  # commit of the last deploy

app = modal.App("neuro240-icl-geometry")
results_vol = modal.Volume.from_name("neuro240-results", create_if_missing=True)
cache_vol = modal.Volume.from_name("neuro240-cache", create_if_missing=True)
hf_vol = modal.Volume.from_name("neuro240-hf", create_if_missing=True)
VOLUMES = {
    str(REMOTE_REPO / "results"): results_vol,
    str(REMOTE_REPO / "data" / "cache"): cache_vol,
    "/hf": hf_vol,
}

if modal.is_local():
    for d in ("prompts", "external"):  # gitignored; may not exist
        (REPO / "data" / d).mkdir(parents=True, exist_ok=True)



def git_env() -> dict[str, str]:
    """Local commit and dirty flag for run metadata (empty strings when unknown)."""
    sys.path.insert(0, str(REPO / "src"))
    from icl_geometry.io import local_git_state

    st = local_git_state()
    return {"ICL_GIT_COMMIT": st["commit"] or "",
            "ICL_GIT_DIRTY": "" if st["dirty"] is None else str(int(st["dirty"]))}


# the git state of the uploaded code; only evaluated locally (the container has no .git and
# runs on the image built here)
GIT_ENV = git_env() if modal.is_local() else {}


def deploy_problems(git: dict[str, str], allow_dirty: bool) -> list[str]:
    """Why the tree must not be deployed (empty: deploy). `git` as from `git_env()`."""
    if allow_dirty:
        return []
    out = []
    if not git.get("ICL_GIT_COMMIT"):
        out.append("no git commit")
    if git.get("ICL_GIT_DIRTY") != "0":
        out.append("the tree is dirty (commit first; NEURO240_ALLOW_DIRTY=1 for smoke tests)")
    return out


def submit_problems(deployed: dict | None, local: dict[str, str], allow: bool) -> list[str]:
    """Why a job must not be submitted to the deployed app (empty: submit)."""
    if allow:
        return []
    if deployed is None:
        return [f"no deploy record ({DEPLOY_STATE.name}): deploy from this tree first"]
    if deployed.get("ICL_GIT_COMMIT") != local.get("ICL_GIT_COMMIT"):
        return [f"the deployed app runs {str(deployed.get('ICL_GIT_COMMIT'))[:10]}, local HEAD "
                f"is {str(local.get('ICL_GIT_COMMIT'))[:10]}: redeploy"]
    return []


ALLOW_DIRTY = os.environ.get("NEURO240_ALLOW_DIRTY") == "1"
if modal.is_local() and sys.argv[1:2] == ["deploy"]:
    _p = deploy_problems(GIT_ENV, ALLOW_DIRTY)
    if _p:
        raise SystemExit("refusing to deploy: " + "; ".join(_p))
    DEPLOY_STATE.parent.mkdir(parents=True, exist_ok=True)
    DEPLOY_STATE.write_text(json.dumps(GIT_ENV))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # jlens is a git dependency
    .uv_sync(str(REPO), frozen=True, extra_options="--no-dev", uv_version="0.13.7")
    .env({"PYTHONPATH": str(REMOTE_REPO / "src"), "HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .workdir(str(REMOTE_REPO))
    .env(GIT_ENV)
    # the deploy-time core count: the container re-imports this module, and without it CPU
    # fell back to 8 there while run_cpu had reserved 16
    .env({"NEURO240_CPU": str(CPU), "NEURO240_CPU_LONG": str(CPU_LONG)})
)
for d in UPLOAD:
    image = image.add_local_dir(REPO / d, str(REMOTE_REPO / d), ignore=["**/__pycache__"])


# ---------------------------------------------------------------------------
# Remote side
# ---------------------------------------------------------------------------


def snapshot(root: Path, skip: tuple[str, ...]) -> dict[str, tuple[int, float]]:
    """Relative path -> (size, mtime) for files under root, not descending into `skip` dirs."""
    out: dict[str, tuple[int, float]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = [d for d in dirnames
                       if d != "__pycache__" and (rel_dir / d).as_posix() not in skip]
        for f in filenames:
            st = (Path(dirpath) / f).stat()
            out[(rel_dir / f).as_posix()] = (st.st_size, st.st_mtime)
    return out


def changed(before: dict[str, tuple[int, float]], after: dict[str, tuple[int, float]]) -> list[str]:
    return sorted(p for p, st in after.items() if before.get(p) != st)


def execute(argv: list[str], git: dict[str, str], n_threads: int) -> None:
    # A warm container reused for a new job still sees the volumes as they were when it
    # started; reload so the job sees runs other containers committed since (2026-11-30: P6-B
    # could not find the P1 run that had finished minutes before it was submitted).
    for vol in (results_vol, cache_vol, hf_vol):
        vol.reload()
    skip = ("results", "data/cache")
    before = snapshot(REMOTE_REPO, skip)
    try:
        # The container reports the host's CPUs (32), not the reserved ones; math libraries
        # sized to 32 threads on 4 reserved cores made one H2 stage 80x slower (2026-11-11).
        threads = {k: str(n_threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "MKL_NUM_THREADS")}
        # unique per job: run dirs of concurrent jobs must not collide on the results volume
        # (io.Run; two same-named runs started in the same minute overwrote each other)
        suffix = {"ICL_RUN_SUFFIX": secrets.token_hex(3)}
        # the reserved cores, for scripts that size a worker pool (run_exp2_h2.py --n-jobs)
        cpus = {"ICL_N_CPUS": str(n_threads)}
        proc = subprocess.run(["python", *argv], cwd=REMOTE_REPO,
                              env={**os.environ, **git, **threads, **suffix, **cpus})
    finally:
        for rel in changed(before, snapshot(REMOTE_REPO, skip)):
            dst = REMOTE_REPO / "results" / TREE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REMOTE_REPO / rel, dst)
            print("kept output outside results/:", rel)
        for vol in (results_vol, cache_vol, hf_vol):
            vol.commit()
    if proc.returncode:
        raise RuntimeError(f"{shlex.join(argv)} exited with code {proc.returncode}")


# 48 GB of host memory: states stream to the cache's memmaps batch by batch (run_behavior), so
# memory no longer grows with the prompt count; the margin covers page cache and analyses
@app.function(image=image, gpu=GPU, cpu=GPU_CPUS, memory=49152, volumes=VOLUMES, timeout=TIMEOUT)
def run_gpu(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, GPU_CPUS)


@app.function(image=image, gpu=GPU_LARGE, cpu=GPU_CPUS, memory=98304, volumes=VOLUMES,
              timeout=TIMEOUT)
def run_gpu_large(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, GPU_CPUS)


@app.function(image=image, cpu=CPU, memory=max(32768, 2048 * CPU), volumes=VOLUMES,
              timeout=TIMEOUT)
def run_cpu(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, CPU)


@app.function(image=image, cpu=CPU_LONG, memory=max(32768, 2048 * CPU_LONG), volumes=VOLUMES,
              timeout=TIMEOUT, nonpreemptible=True)
def run_cpu_long(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, CPU_LONG)


# ---------------------------------------------------------------------------
# Local side
# ---------------------------------------------------------------------------


def parse_cmd(cmd: str) -> list[str]:
    """Accept RUNBOOK lines as written: a leading `uv run python` or `python` is dropped."""
    argv = shlex.split(cmd)
    for prefix in (["uv", "run", "python"], ["python"]):
        if argv[: len(prefix)] == prefix:
            argv = argv[len(prefix):]
            break
    if not argv or not (REPO / argv[0]).is_file():
        raise SystemExit(f"not a script in this repo: {argv[0] if argv else cmd!r}")
    return argv


def local_path(volume_path: str) -> Path:
    """Where a results-volume file belongs in the local tree."""
    if volume_path.startswith(f"{TREE}/"):
        return REPO / volume_path.removeprefix(f"{TREE}/")
    return REPO / "results" / volume_path


def pull_results() -> None:
    """Download results-volume files that are new or changed since the last pull."""
    state = json.loads(PULL_STATE.read_text()) if PULL_STATE.exists() else {}
    n = 0
    for entry in results_vol.listdir("/", recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        path = entry.path.lstrip("/")
        dst = local_path(path)
        if dst.exists() and state.get(path) == entry.mtime:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with tmp.open("wb") as f:
            results_vol.read_file_into_fileobj(path, f)
        tmp.replace(dst)
        state[path] = entry.mtime
        n += 1
    PULL_STATE.parent.mkdir(parents=True, exist_ok=True)
    PULL_STATE.write_text(json.dumps(state, indent=1, sort_keys=True))
    print(f"pulled {n} file(s) into {REPO}")


def function_name(cpu: bool, large: bool, long: bool = False) -> str:
    if cpu and large:
        raise SystemExit("--cpu and --large are exclusive")
    if long and not cpu:
        raise SystemExit("--long is for CPU jobs (--cpu --long)")
    return ("run_cpu_long" if long else "run_cpu") if cpu else \
        "run_gpu_large" if large else "run_gpu"


@app.local_entrypoint()
def main(cmd: str, cpu: bool = False, large: bool = False, long: bool = False,
         pull: bool = True) -> None:
    argv = parse_cmd(cmd)
    name = function_name(cpu, large, long)
    fn = {"run_cpu": run_cpu, "run_cpu_long": run_cpu_long, "run_gpu": run_gpu,
          "run_gpu_large": run_gpu_large}[name]
    where = ("cpu-long" if long else "cpu") if cpu else GPU_LARGE if large else GPU
    print(f"running on Modal ({where}): python {shlex.join(argv)}")
    try:
        fn.remote(argv, GIT_ENV)
    finally:
        if pull:
            pull_results()


@app.local_entrypoint()
def submit(cmd: str, cpu: bool = False, large: bool = False, long: bool = False) -> None:
    """Start `cmd` on the *deployed* app (`modal deploy scripts/modal_app.py`) and return at
    once. The call belongs to the deployed app, so it keeps running when this client exits."""
    argv = parse_cmd(cmd)
    name = function_name(cpu, large, long)
    deployed = json.loads(DEPLOY_STATE.read_text()) if DEPLOY_STATE.exists() else None
    problems = submit_problems(deployed, GIT_ENV, ALLOW_DIRTY)
    if problems:
        raise SystemExit("refusing to submit: " + "; ".join(problems))
    # {}: the job records the git state baked into the deployed image (the code it runs),
    # not the state of the tree at submit time
    call = modal.Function.from_name(app.name, name).spawn(argv, {})
    print(f"submitted to the deployed app ({name}): python {shlex.join(argv)}")
    print(f"function call {call.object_id}; fetch outputs later with `make remote-pull`")


@app.local_entrypoint()
def pull() -> None:
    pull_results()
