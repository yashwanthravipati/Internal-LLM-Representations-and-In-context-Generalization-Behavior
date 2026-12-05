"""I/O conventions: prompts (JSONL), behavior (parquet), activation caches (fp16 memmaps),
run directories with resolved config and metadata. See PLAN §7.3."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
# `git status` pathspecs for the dirty flag: what a run executes or reads (review A6), so a ticket
# edit or a report pulled from an earlier run doesn't mark the next run as dirty. Untracked files
# count in the code paths (a new module changes the code) but not in data/items, where runs write
# derived tables (knowledge_<model>.parquet, token_info_<model>.parquet).
CODE_PATHSPEC = ("src", "scripts", "configs", "pyproject.toml", "uv.lock")
DATA_PATHSPEC = ("data/items",)
CACHE_DIR = REPO_ROOT / "data" / "cache"
# Activation-cache format: 2 = streamed writer, demo positions in demo_index, meta.json with
# the model revision, dtypes, saved demo states and fp16 overflow counts (second review).
CACHE_FORMAT = 2


# ---------------------------------------------------------------------------
# Run configs
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """One experiment run. Loaded from `configs/runs/*.yaml`; unknown keys go in `extra`."""

    exp: str
    model: str
    prompt_set: str
    desc: str = "run"
    positions: list[str] = field(default_factory=lambda: ["query_item", "decision"])
    layers: list[int] | str = "all"
    batch_size: int = 16
    dtype: str = "float32"
    device: str = "auto"
    seed: int = 0
    output_dir: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        raw = yaml.safe_load(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        # a saved config (to_dict) already has an `extra` mapping: merge it, don't nest it
        extra = dict(raw.pop("extra", None) or {})
        extra |= {k: v for k, v in raw.items() if k not in known}
        return cls(**{k: v for k, v in raw.items() if k in known}, extra=extra)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rel_path(path: str | Path) -> str:
    """`path` relative to the repo root when it is inside it, else as given."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


REMOTE_REPO = "/repo"  # the repo root inside Modal containers (scripts/modal_app.py)


def repo_path(path: str | Path) -> Path:
    """A path recorded by a run, made local: relative paths are taken from the repo root, and
    absolute paths under the Modal container's /repo are mapped onto this checkout, so runs
    made on Modal can be re-analysed here (2026-12-02 review)."""
    p = str(path)
    if p == REMOTE_REPO or p.startswith(REMOTE_REPO + "/"):
        return REPO_ROOT / p[len(REMOTE_REPO):].lstrip("/")
    return REPO_ROOT / p


def model_short_name(model_id: str) -> str:
    """'Qwen/Qwen3.5-0.8B' -> 'qwen3.5-0.8b' (used in run IDs and cache paths)."""
    return model_id.split("/")[-1].lower()


def make_run_id(exp: str, model: str, desc: str, now: dt.datetime | None = None) -> str:
    """`<YYYYMMDD-HHMM>_<exp>_<model>_<desc>`."""
    now = now or dt.datetime.now()
    return f"{now:%Y%m%d-%H%M}_{exp}_{model_short_name(model)}_{desc}"


# ---------------------------------------------------------------------------
# Run directories and metadata
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state() -> dict[str, Any]:
    if "ICL_GIT_COMMIT" in os.environ:  # remote runs (scripts/modal_app.py) have no .git
        dirty = os.environ.get("ICL_GIT_DIRTY", "")
        return {"commit": os.environ["ICL_GIT_COMMIT"] or None,
                "dirty": bool(int(dirty)) if dirty else None}
    return local_git_state()


def local_git_state() -> dict[str, Any]:
    """Commit and dirty flag of the working tree at REPO_ROOT (see CODE_PATHSPEC)."""
    commit = _git("rev-parse", "HEAD")
    code = _git("status", "--porcelain", "--", *CODE_PATHSPEC)
    data = _git("status", "--porcelain", "--untracked-files=no", "--", *DATA_PATHSPEC)
    if code is None or data is None:
        return {"commit": commit, "dirty": None}
    return {"commit": commit, "dirty": bool(code or data)}


def package_versions(names: tuple[str, ...] = (
    "torch", "transformers", "numpy", "scipy", "pandas", "scikit-learn", "jlens",
)) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine()}
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
        info["mps"] = torch.backends.mps.is_available()
    except ImportError:
        pass
    return info


class Run:
    """A results directory: `results/<run_id>/` with `config.yaml` and `metadata.json`.

    Use as a context manager so the end time and status are recorded even on failure.
    """

    def __init__(self, config: RunConfig, root: Path = RESULTS_DIR, run_id: str | None = None):
        self.config = config
        self.run_id = run_id or make_run_id(config.exp, config.model, config.desc)
        # Jobs in separate Modal containers cannot see each other's new run dirs on the shared
        # results volume, so two same-named runs started in the same minute would write into
        # one dir (seen 2026-11-30). The Modal runner gives each job a unique ICL_RUN_SUFFIX.
        suffix = os.environ.get("ICL_RUN_SUFFIX")
        if suffix and run_id is None and not config.output_dir:
            self.run_id = f"{self.run_id}-{suffix}"
        self.dir = Path(config.output_dir) if config.output_dir else root / self.run_id
        self.metadata: dict[str, Any] = {}

    def __enter__(self) -> Run:
        if not self.config.output_dir:
            base, k = self.dir, 2
            while self.dir.exists():  # two runs started in the same minute
                self.dir = base.with_name(f"{base.name}-{k}")
                k += 1
            self.run_id = self.dir.name
        self.dir.mkdir(parents=True, exist_ok=False)
        config_text = yaml.safe_dump(self.config.to_dict(), sort_keys=False)
        (self.dir / "config.yaml").write_text(config_text)
        self.metadata = {
            "run_id": self.run_id,
            "git": git_state(),
            "packages": package_versions(),
            "device": device_info(),
            "host": platform.node(),
            "start": dt.datetime.now().isoformat(timespec="seconds"),
        }
        self._write_metadata()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.metadata["end"] = dt.datetime.now().isoformat(timespec="seconds")
        loading = sys.modules.get("icl_geometry.models.loading")
        if loading is not None and loading.LOADED_REVISIONS:  # HF commit of each loaded model
            self.metadata["model_revisions"] = dict(loading.LOADED_REVISIONS)
        self.metadata["status"] = "failed" if exc_type else "ok"
        if exc_type:
            self.metadata["error"] = repr(exc)
        self._write_metadata()

    def _write_metadata(self) -> None:
        (self.dir / "metadata.json").write_text(json.dumps(self.metadata, indent=2, default=str))

    def path(self, name: str) -> Path:
        return self.dir / name


# ---------------------------------------------------------------------------
# Prompts and behavior
# ---------------------------------------------------------------------------


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_set_hash(records: list[dict[str, Any]]) -> str:
    """Content hash of a prompt set (order-sensitive), 12 hex chars. Used in cache paths
    so a changed prompt set never reuses a stale activation cache."""
    h = hashlib.sha256()
    for rec in records:
        h.update(json.dumps(rec, sort_keys=True).encode())
        h.update(b"\n")
    return h.hexdigest()[:12]


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Where a run's numbers come from
# ---------------------------------------------------------------------------


def run_splits(run_dir: str | Path) -> set[str]:
    """The data splits a results run is based on: its summary's `split`, else the splits of
    the behavior runs it read (`extra.behavior`), else of its own prompt set."""
    run_dir = REPO_ROOT / run_dir
    summ = run_dir / "summary.json"
    if summ.exists():
        split = json.loads(summ.read_text()).get("split")
        if split is not None:
            return set(split) if isinstance(split, list) else {split}
    cfg = RunConfig.from_yaml(run_dir / "config.yaml")
    behavior = cfg.extra.get("behavior")
    if behavior:
        return set().union(*(run_splits(b) for b in
                             (behavior if isinstance(behavior, list) else [behavior])))
    return {r["split"] for r in read_jsonl(REPO_ROOT / cfg.prompt_set)}


def require_val_source(source: str, model: str, what: str) -> None:
    """Stops unless `source` (a run whose selection is reused) is a val run of `model`
    (second review: B7 sources)."""
    cfg = RunConfig.from_yaml(REPO_ROOT / source / "config.yaml")
    splits = run_splits(source)
    if splits != {"val"} or cfg.model != model:
        raise SystemExit(f"{what} {source} is a {sorted(splits)} run of {cfg.model}; it must be "
                         f"a val run of {model}")


# ---------------------------------------------------------------------------
# Activation caches
# ---------------------------------------------------------------------------


def activation_dir(model: str, set_hash: str, root: Path = CACHE_DIR) -> Path:
    return root / model_short_name(model) / set_hash


class ActivationWriter:
    """Writes `<dir>/<position>.npy` fp16 memmaps of shape [n_prompts, n_layers+1, d_model]
    plus `<dir>/index.parquet` (row -> prompt_id).

    Everything is written into `<dir>.partial/` and renamed on `close()`, so an interrupted
    run never leaves a cache that looks complete. `allocate` hands the memmaps to the forward
    pass (`behavior.scoring.run_forward`), which then writes states batch by batch instead of
    holding them all in memory.
    """

    def __init__(
        self,
        out_dir: str | Path,
        prompt_ids: list[str],
        positions: list[str],
        n_states: int,
        d_model: int,
        dtype: str = "float16",
    ):
        self.out_dir = Path(out_dir)
        if self.out_dir.exists():
            raise FileExistsError(f"activation cache already exists: {self.out_dir}")
        self.tmp_dir = self.out_dir.with_name(self.out_dir.name + ".partial")
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)
        self.tmp_dir.mkdir(parents=True)
        self.prompt_ids = list(prompt_ids)
        self.shape = (len(prompt_ids), n_states, d_model)
        self.dtype = np.dtype(dtype)
        self.arrays = {
            pos: np.lib.format.open_memmap(
                self.tmp_dir / f"{pos}.npy", mode="w+", dtype=self.dtype, shape=self.shape
            )
            for pos in positions
        }
        # rows written per position (and per demo row), so `close` refuses a cache with gaps
        self.written = {pos: np.zeros(len(prompt_ids), dtype=bool) for pos in positions}
        self.demo_array: np.ndarray | None = None
        self.demo_written: np.ndarray | None = None

    def write(self, rows: np.ndarray | list[int], position: str, values: np.ndarray) -> None:
        """values: [len(rows), n_states, d_model]."""
        self.arrays[position][rows] = values.astype(self.dtype, copy=False)
        self.written[position][rows] = True

    def allocate(self, position: str, shape: tuple[int, ...]) -> np.ndarray:
        """The memmap a forward pass fills directly, a per-prompt position or `demo_items`
        (finish those with `write_demo_states(None, ...)`). The forward pass reports each
        batch it wrote through `mark`."""
        if position == "demo_items":
            self.demo_array = np.lib.format.open_memmap(
                self.tmp_dir / "demo_items.npy", mode="w+", dtype=self.dtype, shape=shape)
            self.demo_written = np.zeros(shape[0], dtype=bool)
            return self.demo_array
        if tuple(shape) != self.shape:
            raise ValueError(f"{position}: shape {shape} != {self.shape}")
        return self.arrays[position]

    def mark(self, position: str, rows) -> None:
        """Rows of `position` (demo rows for `demo_items`) that a forward pass has written."""
        if position == "demo_items":
            self.demo_written[rows] = True
        else:
            self.written[position][rows] = True

    def write_demo_states(self, states: np.ndarray | None, index: pd.DataFrame,
                          contexts: pd.DataFrame, state_indices: list[int]) -> None:
        """Demo-item states stored once per demo context (`behavior.scoring.DemoStates`):
        demo_items.npy [n_rows, n_saved_states, d], demo_index.parquet (row, context, k, pos,
        item, label), demo_contexts.parquet (prompt_id, context), demo_states.json (saved states).
        `states` is the array to save, or the memmap from `allocate` (pass it or None)."""
        if states is None or states is self.demo_array:
            if self.demo_array is None:
                raise ValueError("no demo_items array was allocated")
            missing = int((~self.demo_written).sum())
            if missing:
                raise RuntimeError(f"{missing} demo rows were never written; refusing to finalize")
            self.demo_array.flush()
        else:
            np.save(self.tmp_dir / "demo_items.npy", states.astype(self.dtype, copy=False))
        write_parquet(index, self.tmp_dir / "demo_index.parquet")
        write_parquet(contexts, self.tmp_dir / "demo_contexts.parquet")
        (self.tmp_dir / "demo_states.json").write_text(json.dumps(list(map(int, state_indices))))

    def write_meta(self, meta: dict[str, Any]) -> None:
        """`meta.json` of the cache (see CACHE_FORMAT), written before `close`."""
        (self.tmp_dir / "meta.json").write_text(json.dumps(
            {"format": CACHE_FORMAT, "cache_dtype": str(self.dtype)} | meta, indent=2,
            default=str))

    def close(self) -> Path:
        missing = {p: int((~w).sum()) for p, w in self.written.items() if (~w).any()}
        if missing:
            raise RuntimeError(f"rows never written {missing}; refusing to finalize")
        for arr in self.arrays.values():
            arr.flush()
        self.arrays.clear()
        self.demo_array = None
        write_parquet(
            pd.DataFrame({"row": np.arange(len(self.prompt_ids)), "prompt_id": self.prompt_ids}),
            self.tmp_dir / "index.parquet",
        )
        os.replace(self.tmp_dir, self.out_dir)
        return self.out_dir


def cache_meta(cache_dir: str | Path) -> dict[str, Any]:
    """A cache's `meta.json` ({} for caches written before CACHE_FORMAT 2)."""
    f = Path(cache_dir) / "meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


_WARNED: set[str] = set()


def _warn_overflow(cache_dir: str | Path) -> None:
    over = cache_meta(cache_dir).get("fp16_overflow") or {}
    if over and str(cache_dir) not in _WARNED:
        _WARNED.add(str(cache_dir))
        print(f"WARNING: {cache_dir} holds states outside the float16 range, stored as inf "
              f"({over}); analyses of those rows will see inf/NaN", flush=True)


def load_demo_states(cache_dir: str | Path) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame,
                                                     list[int]]:
    """(read-only memmap [n_rows, n_saved_states, d], demo index, prompt -> context table,
    saved state indices). Axis 1 of the memmap follows the saved state indices, not 0..L."""
    cache_dir = Path(cache_dir)
    _warn_overflow(cache_dir)
    states = np.load(cache_dir / "demo_items.npy", mmap_mode="r")
    return (states, pd.read_parquet(cache_dir / "demo_index.parquet"),
            pd.read_parquet(cache_dir / "demo_contexts.parquet"),
            json.loads((cache_dir / "demo_states.json").read_text()))


def load_activations(cache_dir: str | Path, position: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns (read-only memmap [n_prompts, n_states, d_model], index dataframe)."""
    cache_dir = Path(cache_dir)
    _warn_overflow(cache_dir)
    acts = np.load(cache_dir / f"{position}.npy", mmap_mode="r")
    index = pd.read_parquet(cache_dir / "index.parquet")
    return acts, index
