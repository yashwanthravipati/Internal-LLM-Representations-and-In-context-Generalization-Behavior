"""Score a prompt set (T-015) and optionally cache residual states (T-020).

    uv run python scripts/run_behavior.py --config configs/runs/pilot_exp2_0.8b.yaml

Config keys (icl_geometry.io.RunConfig): model, prompt_set (JSONL path), positions, batch_size,
dtype, device, seed, plus extras: `calibrate` (default true), `cache_activations` (default
false), `limit` (first N prompts, for smoke runs), `demo_states` (which states to keep for the
`demo_items` position: "all" (default), "step:k" = every k-th state plus the last, or a list),
`cache_dtype` (float16, the default, or float32 if float16 overflows: double the size).

Outputs: results/<run_id>/behavior.parquet, summary.json; activations (if requested) in
data/cache/<model>/<prompt_set_hash>/ with the hash recorded in metadata.json. States stream to
the cache's memmaps during the forward pass, so memory does not grow with the prompt count. An
existing cache is checked before the model runs: if it has every requested file, the current
format, the same model revision, dtypes and saved demo states, and no float16 overflow (its
meta.json), the run scores behavior only; if not, it stops. States outside the float16 range
are counted per position (run metadata and the cache's meta.json, `fp16_overflow`); the
loaders warn about them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from icl_geometry import io
from icl_geometry.behavior.scoring import score_records
from icl_geometry.models.loading import load_model
from icl_geometry.utils.seed import seed_everything


def demo_state_indices(spec, n_states: int) -> list[int] | None:
    """`demo_states` config value -> saved state indices (None = all)."""
    if spec in (None, "all"):
        return None
    if isinstance(spec, str) and spec.startswith("step:"):
        k = int(spec.split(":")[1])
        return sorted(set(range(0, n_states, k)) | {n_states - 1})
    return sorted(int(s) for s in spec)


def cache_problems(out: Path, positions: tuple[str, ...], demo_idx: list[int] | None,
                   n_states: int, expect: dict) -> list[str]:
    """Why an existing cache cannot be reused ([] if it can): missing files, an older format,
    another model revision, forward dtype or cache dtype, other saved demo states, or float16
    overflow (second review 1c)."""
    need = [f"{p}.npy" for p in positions if p != "demo_items"] + ["index.parquet", "meta.json"]
    if "demo_items" in positions:
        need += ["demo_items.npy", "demo_index.parquet", "demo_contexts.parquet",
                 "demo_states.json"]
    bad = [f"missing {f}" for f in need if not (out / f).exists()]
    if bad:
        return bad
    meta = io.cache_meta(out)
    if meta.get("format") != io.CACHE_FORMAT:
        bad.append(f"format {meta.get('format')}, current {io.CACHE_FORMAT}")
    for key, want in expect.items():
        if meta.get(key) != want:
            bad.append(f"{key} {meta.get(key)!r}, this run {want!r}")
    if meta.get("fp16_overflow"):
        bad.append(f"float16 overflow {meta['fp16_overflow']}")
    if "demo_items" in positions:
        saved = json.loads((out / "demo_states.json").read_text())
        if saved != (list(range(n_states)) if demo_idx is None else demo_idx):
            bad.append(f"saved demo states {saved}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N prompts only, overriding the config (smoke runs)")
    args = ap.parse_args()
    cfg = io.RunConfig.from_yaml(args.config)
    if args.limit:
        cfg.extra["limit"] = args.limit
        cfg.desc += f"-limit{args.limit}"
    seed_everything(cfg.seed)
    records = io.read_jsonl(io.REPO_ROOT / cfg.prompt_set)
    if cfg.extra.get("limit"):
        records = records[: cfg.extra["limit"]]
    set_hash = io.prompt_set_hash(records)
    cache = cfg.extra.get("cache_activations", False)
    positions = tuple(cfg.positions) if cache else ()

    with io.Run(cfg) as run:
        run.metadata["prompt_set_hash"] = set_hash
        run.metadata["n_prompts"] = len(records)
        t0 = time.time()
        lm = load_model(cfg.model, cfg.dtype, cfg.device)
        n_states = lm.n_layers + 1
        demo_idx = demo_state_indices(cfg.extra.get("demo_states"), n_states)
        out = io.activation_dir(cfg.model, set_hash)
        cache_dtype = cfg.extra.get("cache_dtype", "float16")
        expect = {"model": cfg.model, "model_revision": lm.revision, "dtype": cfg.dtype,
                  "cache_dtype": cache_dtype}
        writer = None
        if cache and out.exists():
            bad = cache_problems(out, positions, demo_idx, n_states, expect)
            if bad:
                raise SystemExit(f"activation cache {out} exists but cannot be reused ("
                                 + "; ".join(bad) + "); move it aside first")
            print("activation cache exists and matches; scoring behavior only:", out)
            positions = ()
        elif cache:
            per_prompt = [p for p in positions if p != "demo_items"]
            writer = io.ActivationWriter(out, [r["prompt_id"] for r in records], per_prompt,
                                         n_states, lm.d_model, dtype=cache_dtype)
        overflow: dict[str, int] = {}
        df, states = score_records(lm, records, cfg.batch_size,
                                   calibrate=cfg.extra.get("calibrate", True),
                                   positions=positions, progress=True,
                                   demo_state_idx=demo_idx,
                                   allocate=writer.allocate if writer else None,
                                   overflow=overflow,
                                   on_write=writer.mark if writer else None)
        run.metadata["forward_seconds"] = round(time.time() - t0, 1)
        io.write_parquet(df, run.path("behavior.parquet"))
        if writer is not None:
            run.metadata["fp16_overflow"] = overflow  # states stored as +-inf, per position
            if overflow:
                print("WARNING: states outside the float16 range (stored as inf):", overflow,
                      "- rerun with cache_dtype: float32 (RUNBOOK §4b step 1)")
            if "demo_items" in positions:
                d = states["demo_items"]
                writer.write_demo_states(d.states, d.index, d.contexts, d.state_indices)
                run.metadata["demo_contexts"] = int(d.index.context.nunique())
            writer.write_meta(expect | {"prompt_set_hash": set_hash,
                                        "n_prompts": len(records),
                                        "positions": list(positions),
                                        "demo_states": (None if demo_idx is None
                                                        else list(demo_idx)),
                                        "fp16_overflow": overflow, "run_id": run.run_id})
            writer.close()
        if cache:
            run.metadata["activation_cache"] = io.rel_path(out)
        summary = {
            "n": len(df),
            "accuracy": float(df.correct.mean()),
            "median_label_mass": float(df.label_mass.median()),
        }
        if "correct_calibrated" in df:
            summary["accuracy_calibrated"] = float(df.correct_calibrated.mean())
        run.path("summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), "\nrun dir:", run.dir)


if __name__ == "__main__":
    main()
