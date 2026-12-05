"""T-033: does the per-prompt shift score predict generalization (H3)?

Needs two scored Exp 2 runs with cached `query_item` (and `decision`) activations: one on the
val split, one on the test split, plus the neutral cache for the same model.

    uv run python scripts/run_exp2_h3.py --val-run results/<val run> --test-run results/<test run>

Procedure (PLAN §6.4, §6.6, §6.9 item 2):
1. For each (domain, cued attribute) and layer, fit the cued axis on val main-condition
   in-context `query_item` reps (difference of class means).
2. Shift score for every prompt = signed projection of (in-context - neutral) on that axis.
3. Select the layer by val AUROC of the shift score for incongruent correctness.
4. On test: AUROC of each predictor set fitted on val, with CIs by bootstrap over query
   items, and the incremental gain of the shift score over the baselines. H3 says the shift
   predicts "beyond neutral geometry", so the headline gain is over the **full baseline**
   (T-035): label bias (content-free margin) + m + the query item's neutral projection on the
   neutral cued axis at the selected layer and at layer 0 + its Zipf frequency and token
   count. None of these uses in-context activations. The gain over label bias + m alone is
   reported next to it. Circular upper reference (reported separately): projection of the
   last-layer `decision` state on its own cued axis.

Cross-fitting (review C5; default since 2026-11-29): test rows get features from axes fit on
all val rows, but a val row's feature from axes fit on all val rows includes the row's own item
(in sample), so the logistic models would train on features that are distributed differently
from the ones they are scored on. Val rows therefore get their features out of fold: axes fit
on the val rows of the other folds (GroupKFold over query items). `--no-cross-fit` gives the
earlier in-sample features. P5's p = (1 + #{bootstrap gains <= 0}) / (1 + n_boot).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from icl_geometry import io
from icl_geometry.analysis.exp2 import (
    item_baselines,
    load_run,
    neutral_feature_from,
    neutral_lookup,
    neutral_matrix,
    shift_feature,
    shift_feature_from,
)
from icl_geometry.analysis.prediction import evaluate, incremental
from icl_geometry.plotting import INK_MUTED, SERIES, apply_style, plt, save


def cross_fit(feature, both: pd.DataFrame, fit_mask: np.ndarray, n_folds: int) -> np.ndarray:
    """`feature(fit_mask) -> values for every row`, with the fit rows themselves scored out of
    fold (folds = query items) and the other rows scored with axes from all fit rows."""
    out = np.asarray(feature(fit_mask), dtype=float).copy()
    idx = np.flatnonzero(fit_mask)
    groups = both.query_item.to_numpy()[idx]
    for tr, te in GroupKFold(n_splits=n_folds).split(idx, groups=groups):
        fm = np.zeros(len(both), bool)
        fm[idx[tr]] = True
        out[idx[te]] = np.asarray(feature(fm), dtype=float)[idx[te]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-run", required=True)
    ap.add_argument("--test-run", required=True)
    ap.add_argument("--layer", type=int, default=None, help="skip selection, use this layer")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-folds", type=int, default=5, help="cross-fitting folds on val")
    ap.add_argument("--no-cross-fit", action="store_true",
                    help="val features in sample (the pre-2026-11-29 procedure)")
    args = ap.parse_args()
    cfg_v, dv, av = load_run(args.val_run)
    cfg_t, dt, at = load_run(args.test_run)
    assert cfg_v.model == cfg_t.model, "val and test runs must use the same model"
    dv["split"], dt["split"] = "val", "test"
    neutral, row_of = neutral_lookup(cfg_v.model)
    n_states = av["query_item"].shape[1]

    out_cfg = io.RunConfig(exp="exp2h3", model=cfg_v.model, prompt_set=cfg_v.prompt_set,
                           desc="h3", extra=vars(args))
    with io.Run(out_cfg) as run:
        # 1-3: layer profile on val (axes fit on val main; evaluated on val incongruent main)
        prof = []
        for layer in range(n_states):
            s = shift_feature(dv, av["query_item"], neutral, row_of, layer,
                              np.ones(len(dv), bool))
            sel = (dv.condition == "main") & ~dv.congruent & np.isfinite(s)
            auc = roc_auc_score(dv.correct[sel], s[sel]) if dv.correct[sel].nunique() > 1 \
                else np.nan
            prof.append({"layer": layer, "val_auroc_shift": auc})
        prof = pd.DataFrame(prof)
        layer = args.layer if args.layer is not None else int(
            prof.loc[prof.val_auroc_shift.idxmax(), "layer"])

        # 4: features on both splits at the chosen layer (axes from val only)
        both = pd.concat([dv, dt], ignore_index=True)
        acts_q = np.concatenate([av["query_item"], at["query_item"]])
        acts_d = np.concatenate([av["decision"], at["decision"]])
        fit_mask = (both.split == "val").to_numpy()

        def feat(fn):
            if args.no_cross_fit:
                return fn(fit_mask)
            return cross_fit(fn, both, fit_mask, args.n_folds)

        nm, nm0, nml = (neutral_matrix(both, neutral, row_of, layer),
                        neutral_matrix(both, neutral, row_of, 0),
                        neutral_matrix(both, neutral, row_of, n_states - 1))
        xq, xd = acts_q[:, layer].astype(np.float64), acts_d[:, n_states - 1].astype(np.float64)
        both["shift_score"] = feat(lambda fm: shift_feature_from(both, xq, nm, fm))
        # the circular reference reads the output-encoding state on the *label* axis: within a
        # label set and label map each cued value has one label (2026-12-02 review: fit across
        # them, the label signal cancelled and the reference sat at chance by construction)
        both["circular_decision_proj"] = feat(lambda fm: shift_feature_from(
            both, xd, nml, fm, by=("domain", "cued_attr", "label_set", "label_map")))
        both["label_bias"] = both.get("cf_margin", 0.0)
        both["m_f"] = both.m.astype(float)
        both["neutral_proj"] = feat(lambda fm: neutral_feature_from(both, nm, fm))
        both["neutral_proj_l0"] = feat(lambda fm: neutral_feature_from(both, nm0, fm))
        both = both.join(item_baselines(both, cfg_v.model))
        data = both[(both.condition == "main") & ~both.congruent].copy()
        data["correct"] = data.correct.astype(int)
        bias_m = ["label_bias", "m_f"]
        full = [*bias_m, "neutral_proj", "neutral_proj_l0", "zipf_query", "n_tokens_query"]
        sets = {"baseline (label bias + m)": bias_m,
                "neutral geometry (selected layer + layer 0)": ["neutral_proj",
                                                                "neutral_proj_l0"],
                "full baseline (+ neutral geometry, frequency, tokens)": full,
                "shift score": ["shift_score"],
                "full baseline + shift": [*full, "shift_score"],
                "CIRCULAR: last-layer decision projection": ["circular_decision_proj"]}
        res = evaluate(data, sets, "correct", n_boot=args.n_boot)
        inc = incremental(data, full, ["shift_score"], "correct", n_boot=args.n_boot)
        inc_bias_m = incremental(data, bias_m, ["shift_score"], "correct", n_boot=args.n_boot)
        io.write_parquet(both.drop(columns=["demos"]), run.path("features.parquet"))
        prof.to_csv(run.path("layer_profile_val.csv"), index=False)
        res.to_csv(run.path("h3_results.csv"), index=False)
        summary = {"selected_layer": layer, "cross_fit": not args.no_cross_fit,
                   "val_run": args.val_run, "test_run": args.test_run,
                   "incremental_shift": inc,
                   "incremental_shift_baseline": full,
                   "incremental_shift_over_bias_m": inc_bias_m,
                   "results": res.to_dict("records")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))

        apply_style()
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.plot(100 * prof.layer / (n_states - 1), prof.val_auroc_shift, color=SERIES[0])
        ax.axhline(0.5, color=INK_MUTED, lw=1, ls=":")
        ax.axvline(100 * layer / (n_states - 1), color=INK_MUTED, lw=1)
        ax.set(xlabel="Normalized depth", ylabel="Val AUROC (incongruent correct)",
               title="H3: shift score by layer (val; selection only)")
        save(fig, run.path("h3_layer_profile.png"))
        lines = [f"# Experiment 2, H3: {cfg_v.model}", "",
                 f"Val run `{args.val_run}`, test run `{args.test_run}`. Layer {layer} "
                 "selected on val; numbers below are on **test** (main condition, incongruent "
                 "queries). The circular row is an upper reference, not a predictor claim.", "",
                 res.round(3).to_markdown(index=False), "",
                 "**H3 (beyond neutral geometry):** incremental AUROC of the shift score over "
                 f"the full baseline: {inc['gain']:.3f} (95% CI {inc['ci_low']:.3f} to "
                 f"{inc['ci_high']:.3f}). Over label bias + m alone: {inc_bias_m['gain']:.3f} "
                 f"(95% CI {inc_bias_m['ci_low']:.3f} to {inc_bias_m['ci_high']:.3f}).", "",
                 "The full baseline uses no in-context activations: label bias, m, the query "
                 "item's neutral projection on the neutral cued axis (selected layer and layer "
                 "0; axes from val items), its Zipf frequency and its token count.", "",
                 "![layer profile](h3_layer_profile.png)"]
        run.path("H3_REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
