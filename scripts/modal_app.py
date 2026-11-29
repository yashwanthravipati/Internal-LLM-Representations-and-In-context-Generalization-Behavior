"""Run any pipeline script on a Modal cloud GPU instead of this laptop (T-008, D-017).

    uv run --group remote modal run scripts/modal_app.py::main \
        --cmd "scripts/run_behavior.py --config configs/runs/exp1_main_val_2b-base.yaml"
    uv run --group remote modal run scripts/modal_app.py::main --cpu \
        --cmd "scripts/run_exp2_h2.py --run results/<run>"
    uv run --group remote modal run scripts/modal_app.py::pull     # outputs of --detach runs

Long jobs: `modal run` keeps a client on the laptop, and when that client loses its connection
(wifi drop, sleep) Modal cancels the job, even with --detach. Deploy once and submit instead;
the job then runs on Modal with no client attached, and `::pull` fetches the outputs later:

    NEURO240_CPU=16 NEURO240_NONPREEMPTIBLE=1 \
        uv run --group remote modal deploy scripts/modal_app.py
    uv run --group remote modal run scripts/modal_app.py::submit --cpu --cmd "scripts/<x>.py ..."

The deployed app holds the code as it was at deploy time: redeploy after changing code.

`make remote CMD="..."`, `make remote-cpu CMD="..."` and `make remote-pull` wrap these.

Each launch uploads the local working tree (src/, scripts/, configs/, data/items/, data/prompts/)
into an image built from uv.lock, then runs `python <cmd>` in /repo. Outputs persist on volumes:

- results/    -> volume neuro240-results, pulled back to results/ after every run
- data/cache/ -> volume neuro240-cache (activation caches stay remote: run their analysis
                 here with --cpu, or fetch one with `modal volume get neuro240-cache <path>`)
- HF_HOME     -> volume neuro240-hf (model weights and lenses, downloaded once)

Files a run writes anywhere else in the tree (e.g. data/items/knowledge_<model>.parquet) are
copied to the results volume under _tree/ and restored to their own paths by the pull.

The container has no .git, so the launcher passes the local commit and dirty flag to
`io.git_state` (ICL_GIT_COMMIT, ICL_GIT_DIRTY). GPU type: NEURO240_GPU (default A10G, the GPU of
every main-model run so far: keep it for runs that feed the same analysis, D-017); `--large`
runs on NEURO240_GPU_LARGE (default A100-80GB) for Qwen3.5-9B-Base in float32; cores of
the CPU container: NEURO240_CPU (default 8); NEURO240_NONPREEMPTIBLE=1 for long CPU jobs.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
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
# Long CPU analyses were preempted repeatedly and restarted from scratch; this opts run_cpu
# out of preemption (Modal bills non-preemptible containers at a higher rate).
NONPREEMPTIBLE = os.environ.get("NEURO240_NONPREEMPTIBLE", "") == "1"
TIMEOUT = 6 * 3600
TREE = "_tree"  # results-volume dir for files written outside results/ and data/cache/
PULL_STATE = REPO / "results" / ".modal_pull.json"  # volume path -> mtime at the last pull
UPLOAD = ["src", "scripts", "configs", "data/items", "data/prompts"]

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
    (REPO / "data" / "prompts").mkdir(parents=True, exist_ok=True)  # gitignored; may not exist

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # jlens is a git dependency
    .uv_sync(str(REPO), frozen=True, extra_options="--no-dev", uv_version="0.13.7")
    .env({"PYTHONPATH": str(REMOTE_REPO / "src"), "HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .workdir(str(REMOTE_REPO))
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
    skip = ("results", "data/cache")
    before = snapshot(REMOTE_REPO, skip)
    try:
        # The container reports the host's CPUs (32), not the reserved ones; math libraries
        # sized to 32 threads on 4 reserved cores made one H2 stage 80x slower (2026-11-11).
        threads = {k: str(n_threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "MKL_NUM_THREADS")}
        proc = subprocess.run(["python", *argv], cwd=REMOTE_REPO,
                              env={**os.environ, **git, **threads})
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


# 48 GB: an Exp 1 states run on 2B holds ~14 GB of states in memory before writing them (T-027)
@app.function(image=image, gpu=GPU, cpu=GPU_CPUS, memory=49152, volumes=VOLUMES, timeout=TIMEOUT)
def run_gpu(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, GPU_CPUS)


@app.function(image=image, gpu=GPU_LARGE, cpu=GPU_CPUS, memory=98304, volumes=VOLUMES,
              timeout=TIMEOUT)
def run_gpu_large(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, GPU_CPUS)


@app.function(image=image, cpu=CPU, memory=max(32768, 2048 * CPU), volumes=VOLUMES,
              timeout=TIMEOUT, nonpreemptible=NONPREEMPTIBLE)
def run_cpu(argv: list[str], git: dict[str, str]) -> None:
    execute(argv, git, CPU)


# ---------------------------------------------------------------------------
# Local side
# ---------------------------------------------------------------------------


def git_env() -> dict[str, str]:
    """Local commit and dirty flag for run metadata (empty strings when unknown)."""
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                 timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    # Same pathspec as icl_geometry.io.CODE_PATHSPEC: run reports don't make the code dirty.
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    return {"ICL_GIT_COMMIT": commit or "",
            "ICL_GIT_DIRTY": "" if status is None else str(int(bool(status)))}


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


def function_name(cpu: bool, large: bool) -> str:
    if cpu and large:
        raise SystemExit("--cpu and --large are exclusive")
    return "run_cpu" if cpu else "run_gpu_large" if large else "run_gpu"


@app.local_entrypoint()
def main(cmd: str, cpu: bool = False, large: bool = False, pull: bool = True) -> None:
    argv = parse_cmd(cmd)
    name = function_name(cpu, large)
    fn = {"run_cpu": run_cpu, "run_gpu": run_gpu, "run_gpu_large": run_gpu_large}[name]
    where = "cpu" if cpu else GPU_LARGE if large else GPU
    print(f"running on Modal ({where}): python {shlex.join(argv)}")
    try:
        fn.remote(argv, git_env())
    finally:
        if pull:
            pull_results()


@app.local_entrypoint()
def submit(cmd: str, cpu: bool = False, large: bool = False) -> None:
    """Start `cmd` on the *deployed* app (`modal deploy scripts/modal_app.py`) and return at
    once. The call belongs to the deployed app, so it keeps running when this client exits."""
    argv = parse_cmd(cmd)
    name = function_name(cpu, large)
    call = modal.Function.from_name(app.name, name).spawn(argv, git_env())
    print(f"submitted to the deployed app ({name}): python {shlex.join(argv)}")
    print(f"function call {call.object_id}; fetch outputs later with `make remote-pull`")


@app.local_entrypoint()
def pull() -> None:
    pull_results()
