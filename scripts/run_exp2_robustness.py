"""T-034: robustness of the Exp 2 claims (H2 ΔSNR, H3 shift-score AUROC) across incidental
prompt variables and alternative analysis choices.

    uv run python scripts/run_exp2_robustness.py --val-run results/<val> --test-run results/<test>

Needs the same inputs as `run_exp2_h3.py` (two scored Exp 2 runs with cached `query_item` and
`decision` activations, plus the neutral cache). The H2 claims use the D-021 windows, as P3 and
P4 do (`--windows`, every `--window-step`-th state of each window to bound the cost); the H3
layer is the max val AUROC of the shift score (same rule as run_exp2_h3.py) unless given.
Claims are evaluated on test, with jackknife CIs for H2 (D-027) and item-bootstrap CIs for H3.
Writes ROBUSTNESS.md (the T-034 table; copy or link it as results/exp2/ROBUSTNESS.md when
reporting), robustness.csv and robustness_wide.csv into a new run directory. Rules for holds /
weakens / fails: `icl_geometry.analysis.robustness` (D-015).

Analysis variations: neutral aggregation (D-011: each single carrier vs the carrier mean) and
outlier handling (D-012: drop top-5 dimensions by mean |activation|, standardization).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis import robustness as rb
from icl_geometry.analysis.exp2 import load_run, neutral_lookup, shift_feature_from


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-run", required=True)
    ap.add_argument("--test-run", required=True)
    ap.add_argument("--windows", default="query_item:5-14,decision:15-19",
                    help="H2 windows, as run_exp2_h2.py (D-021)")
    ap.add_argument("--window-step", type=int, default=1, help="every k-th state of a window")
    ap.add_argument("--h3-layer", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=500, help="H3 item-bootstrap draws")
    ap.add_argument("--n-blocks", type=int, default=20,
                    help="H2 grouped jackknife: blocks of query items")
    ap.add_argument("--min-n", type=int, default=16, help="min prompts per cell, else n/a")
    ap.add_argument("--all-test-groups", action="store_true",
                    help="also evaluate test groups the val run lacks (default: only the val "
                    "groups, as P3/P4 with --groups-from)")
    ap.add_argument("--desc", default="robustness")
    args = ap.parse_args()
    cfg_v, dv, av = load_run(args.val_run)
    cfg_t, dt, at = load_run(args.test_run)
    assert cfg_v.model == cfg_t.model, "val and test runs must use the same model"
    dv["split"], dt["split"] = "val", "test"
    df = pd.concat([dv, dt], ignore_index=True)
    acts = np.concatenate([av["query_item"], at["query_item"]])
    windows = {}
    for w in filter(None, args.windows.split(",")):
        position, span = w.split(":")
        first, last = (int(v) for v in span.split("-"))
        windows[position] = list(range(first, last + 1, args.window_step))
    neutral, row_of = neutral_lookup(cfg_v.model)
    n_states = acts.shape[1]
    fit = (df.split == "val").to_numpy()
    ev = (df.split == "test").to_numpy()
    group_cols = ["domain", "cued_attr", "m"]
    val_groups = set(dv[dv.condition.isin(["main", "random_label"])][group_cols]
                     .itertuples(index=False, name=None))
    in_val = np.array([g in val_groups for g in df[group_cols].itertuples(index=False,
                                                                          name=None)])
    n_test_groups = df[ev][group_cols].drop_duplicates().shape[0]
    if not args.all_test_groups:  # second review: the same groups as P3/P4
        ev = ev & in_val
    val = df[fit].reset_index(drop=True)

    def X_at(layer):
        return acts[:, layer].astype(np.float64)

    # H3 layer selection on val only
    h3_layer = args.h3_layer
    if h3_layer is None:
        prof = []
        for s in range(n_states):
            Xn = rb.neutral_variants(df, neutral, row_of, s)["carrier_mean"]
            score = shift_feature_from(df, X_at(s), Xn, fit)
            prof.append(rb.h3_bootstrap(val, score[fit], n_boot=0).estimate.iloc[0])
        h3_layer = int(np.nanargmax(prof))

    out_cfg = io.RunConfig(exp="exp2robust", model=cfg_v.model, prompt_set=cfg_v.prompt_set,
                           desc=args.desc, extra=vars(args) | {"windows_used": windows,
                                                               "h3_layer": h3_layer})
    with io.Run(out_cfg) as run:
        Xq = [X_at(s) for s in windows["query_item"]]
        Xd = None
        if "decision" in windows:
            dec = np.concatenate([av["decision"], at["decision"]])
            Xd = [dec[:, s].astype(np.float64) for s in windows["decision"]]
        X3 = X_at(h3_layer)
        alts = rb.neutral_variants(df, neutral, row_of, h3_layer)
        Xn = alts.pop("carrier_mean")
        def transforms(X_ref):  # D-012 alternatives, fitted per layer on val main rows
            return {k: f for k, f in rb.transform_variants(X_ref).items() if k != "raw"}

        table = rb.robustness_table(df, Xq, X3, Xn, fit, ev, neutral_alts=alts,
                                    transforms=transforms, n_boot=args.n_boot,
                                    min_n=args.min_n, X_dec=Xd, n_blocks=args.n_blocks)
        wide = rb.pivot_cells(table)
        table.to_csv(run.path("robustness.csv"), index=False)
        wide.to_csv(run.path("robustness_wide.csv"))
        full = table[table.variation == "all"].set_index("claim").estimate.to_dict()
        n_groups = df[ev][group_cols].drop_duplicates().shape[0]
        summary = {"windows": windows, "h3_layer": h3_layer, "n_states": n_states,
                   "groups_evaluated": n_groups, "test_groups": n_test_groups,
                   "full_data_estimates": full,
                   "cell_counts": table.cell.value_counts().to_dict()}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))

        smoke = ["**SMOKE TEST: plumbing check only, not a result.**", ""] \
            if "smoke" in args.desc else []
        lines = [f"# Experiment 2 robustness (T-034): {cfg_v.model}", "", *smoke,
                 f"Val run `{args.val_run}` (layer selection, shift axes), test run "
                 f"`{args.test_run}` (all estimates). H2 over the D-021 windows (states "
                 f"{windows}; 0 = embeddings, of {n_states}); H3 at `query_item` state "
                 f"{h3_layer}.", "",
                 "Cells (D-015): **holds** = the 95% CI excludes the null on the reference side; "
                 "**weakens** = the CI includes the null (whatever the side of the estimate); "
                 "**fails** = the CI excludes the null on the opposite side (a significant "
                 "reversal); **n/a** = too few prompts "
                 f"(< {args.min_n}) or no CI. The reference side is the side of the full-data "
                 "estimate when its CI excludes the null, else the hypothesized direction (+). "
                 "Nulls: ΔSNR 0, AUROC 0.5. CIs: jackknife over blocks of query items for H2 "
                 f"({args.n_blocks} blocks, SE as D-027, t quantile with {args.n_blocks - 1} df), "
                 f"item bootstrap for H3 ({args.n_boot} draws). "
                 "The tests of P3/P4 themselves are in the H2 run (run_exp2_h2.py). "
                 f"Groups (domain x cue x m): {n_groups} of the test run's {n_test_groups}"
                 + ("" if args.all_test_groups else ", those the val run has, as P3/P4")
                 + ". D-012 transforms are fitted on each layer's val main-condition rows.",
                 "",
                 "## Table", "", wide.T.to_markdown(), "",
                 "## Estimates and CIs", "", table.round(3).to_markdown(index=False)]
        run.path("ROBUSTNESS.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:12]), "\nrun dir:", run.dir)


if __name__ == "__main__":
    main()
