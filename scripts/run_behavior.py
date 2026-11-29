"""Score a prompt set (T-015) and optionally cache residual states (T-020).

    uv run python scripts/run_behavior.py --config configs/runs/pilot_exp2_0.8b.yaml

Config keys (icl_geometry.io.RunConfig): model, prompt_set (JSONL path), positions, batch_size,
dtype, device, seed, plus extras: `calibrate` (default true), `cache_activations` (default
false), `limit` (first N prompts, for smoke runs), `demo_states` (which states to keep for the
`demo_items` position: "all" (default), "step:k" = every k-th state plus the last, or a list).

Outputs: results/<run_id>/behavior.parquet, summary.json; activations (if requested) in
data/cache/<model>/<prompt_set_hash>/ with the hash recorded in metadata.json.
"""

from __future__ import annotations

import argparse
import json
import time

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = io.RunConfig.from_yaml(args.config)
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
        demo_idx = demo_state_indices(cfg.extra.get("demo_states"), lm.n_layers + 1)
        df, states = score_records(lm, records, cfg.batch_size,
                                   calibrate=cfg.extra.get("calibrate", True),
                                   positions=positions, progress=True,
                                   demo_state_idx=demo_idx)
        run.metadata["forward_seconds"] = round(time.time() - t0, 1)
        io.write_parquet(df, run.path("behavior.parquet"))
        if cache:
            out = io.activation_dir(cfg.model, set_hash)
            if out.exists():
                print("activation cache exists, not overwriting:", out)
            else:
                per_prompt = [p for p in positions if p != "demo_items"]
                w = io.ActivationWriter(out, list(df.prompt_id), per_prompt,
                                        lm.n_layers + 1, lm.d_model)
                for p in per_prompt:
                    w.write(list(range(len(df))), p, states[p])
                if "demo_items" in positions:
                    d = states["demo_items"]
                    w.write_demo_states(d.states, d.index, d.contexts, d.state_indices)
                    run.metadata["demo_contexts"] = int(d.index.context.nunique())
                w.close()
            run.metadata["activation_cache"] = str(out.relative_to(io.REPO_ROOT))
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
