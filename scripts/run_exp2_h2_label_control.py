"""T-032 control: is the decision-position H2 effect more than the model's own answer?

    uv run python scripts/run_exp2_h2_label_control.py --run results/<exp2 run with activations>

At the decision position the model's predicted label is encoded, and when the model follows
the demonstrated rule that label coincides with the cued attribute value. So the cued
attribute becomes separable there whether or not the attribute itself is represented. This
script computes the D-021 window statistics twice: on the raw states, and after subtracting,
within each (domain, cued attribute, m, condition), the mean state of the prompts with the
same predicted label. If the effect is only the label, it vanishes after the subtraction; the
uncued attribute (which coincides with the label on congruent queries) is a built-in check.

Predicted label = the label the model scored higher (`correct_label` if `correct`, else
`incorrect_label`). Exploratory, like the windows themselves (D-021).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis.robustness import h2_window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir with behavior + activation cache")
    ap.add_argument("--windows", default="decision:15-19",
                    help="position:first-last state index (inclusive), comma-separated")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    windows = {}
    for w in filter(None, args.windows.split(",")):
        position, span = w.split(":")
        first, last = (int(v) for v in span.split("-"))
        windows[position] = list(range(first, last + 1))
    src = io.REPO_ROOT / args.run
    meta_run = json.loads((src / "metadata.json").read_text())
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    beh = pd.read_parquet(src / "behavior.parquet")
    cache = io.REPO_ROOT / meta_run["activation_cache"]
    group_cols = ("domain", "cued_attr", "m")

    out_cfg = io.RunConfig(exp="exp2h2label", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc="label-control",
                           extra={"source_run": args.run, "windows": windows,
                                  "n_boot": args.n_boot, "n_perm": args.n_perm})
    with io.Run(out_cfg) as run:
        tables = []
        for position, layers in windows.items():
            acts, index = io.load_activations(cache, position)
            meta = index.merge(prompts, on="prompt_id").merge(beh, on="prompt_id")
            meta = meta.sort_values("row").reset_index(drop=True)
            assert (meta.row.to_numpy() == np.arange(len(meta))).all()
            meta["pred_label"] = np.where(meta.correct.astype(bool), meta.correct_label,
                                          meta.incorrect_label)
            Xs = [np.asarray(acts[:, layer], dtype=np.float64) for layer in layers]
            for variant, resid in (("raw", None), ("minus predicted-label mean", "pred_label")):
                t0 = time.time()
                w = h2_window(Xs, meta, args.n_boot, args.n_perm, group_cols=group_cols,
                              n_jobs=args.n_jobs, verbose=True, residualize=resid)
                print(f"{position} {variant}: {time.time() - t0:.0f} s", flush=True)
                w.insert(0, "states", variant)
                w.insert(0, "layers", f"{layers[0]}-{layers[-1]}")
                w.insert(0, "position", position)
                tables.append(w)
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(run.path("h2_label_control.csv"), index=False)
        lines = [
            f"# Experiment 2, H2 label control: {cfg.model}", "",
            f"Source run `{args.run}`. Window statistics as in D-021 (mean over the window's "
            "layers and over domain × cue × m groups; 95% CI: bootstrap over query items; "
            "`perm_p`: one-sided, main / random-label labels shuffled within groups), on the "
            "raw states and after subtracting, within each group and condition, the mean "
            "state of the prompts with the same predicted label. EXPLORATORY.", "",
            table.drop(columns=["n_boot", "n_perm"]).round(4).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines))
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
