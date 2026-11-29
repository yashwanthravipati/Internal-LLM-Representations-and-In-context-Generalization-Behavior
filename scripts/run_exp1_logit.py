"""Logistic model of the LLM's answers in Exp 1 with clustered uncertainty (D-026 as amended
2026-11-29, T-100; secondary).

    uv run python scripts/run_exp1_logit.py --behavior results/<exp1 behavior run> \
        --theory results/<Exp 1 analysis run> [--representation ... --layer ... --drop-missing]

The theory options are those of run_exp1_sequence_theory.py (an Exp 1 analysis, lens-geometry or
human-geometry run gives Eq. 1's SNR per task; the layer is the theory run's, so on test it was
chosen on val). No model is run. See analysis/clustered_logit.py: logit P(correct) = SNR
(standardized) + demo-order indicators + m + label, with pair-clustered SEs and
category-bootstrap intervals (the primary ones). Fitted with and without the SNR.

Outputs: coefficients.csv, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from make_figures import exp1_logit
from run_exp1_sequence_theory import load_prompts

from icl_geometry import io
from icl_geometry.analysis.clustered_logit import fit_clustered_logit, model_frame
from icl_geometry.plotting import apply_style, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", nargs="+", required=True)
    ap.add_argument("--theory", required=True)
    ap.add_argument("--representation", default=None)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--drop-missing", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000, help="category-bootstrap refits")
    ap.add_argument("--desc", default="logit")
    args = ap.parse_args()

    df, source = load_prompts(args.behavior, args.theory, args.representation, args.layer,
                              args.drop_missing)
    frame = model_frame(df)
    cfg = io.RunConfig(exp="exp1logit", model=df.model.iloc[0],
                       prompt_set=",".join(args.behavior), desc=args.desc,
                       extra=vars(args) | source)
    with io.Run(cfg) as run:
        tabs, info = [], {}
        for label, use_snr in (("with geometry", True), ("order only", False)):
            tab, inf = fit_clustered_logit(frame, use_snr=use_snr, n_boot=args.n_boot)
            tabs.append(tab.assign(model=label))
            info[label] = inf
            print(label, inf, flush=True)
        coef = pd.concat(tabs, ignore_index=True)
        coef.to_csv(run.path("coefficients.csv"), index=False)
        snr = coef[(coef.model == "with geometry") & (coef.term == "snr_z")].iloc[0]
        summary = {"exploratory": source["split"] != "test", **source, "n_prompts": len(df),
                   "fits": info,
                   "snr_coefficient": {k: float(snr[k]) for k in (
                       "estimate", "naive_se", "cluster_se", "cluster_ci_low",
                       "cluster_ci_high", "boot_ci_low", "boot_ci_high")}}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_logit({"logitmodel": run.dir}), run.path("exp1_logit.png"))
        lines = [f"# Experiment 1: logistic model with clustered uncertainty ({cfg.model})", "",
                 "**Secondary (D-026, T-100).** logit P(correct) = SNR (standardized) + "
                 "demo-order indicators + m + label, maximum likelihood. Intervals: "
                 "category bootstrap (primary; categories resampled, model refitted) and "
                 "pair-clustered sandwich SEs; naive SEs for comparison only. Behavior "
                 f"{', '.join(f'`{b}`' for b in args.behavior)} ({source['split']}, "
                 f"{len(df)} prompts); SNR from `{args.theory}` ({source['representation']}, "
                 f"layer {source['layer']}).", "",
                 f"SNR coefficient (log-odds per SD of SNR): {snr.estimate:+.3f}, category "
                 f"bootstrap [{snr.boot_ci_low:+.3f}, {snr.boot_ci_high:+.3f}], pair-clustered "
                 f"[{snr.cluster_ci_low:+.3f}, {snr.cluster_ci_high:+.3f}] (naive SE "
                 f"{snr.naive_se:.3f}, clustered {snr.cluster_se:.3f}).", "",
                 "Fits: " + "; ".join(f"{k}: converged {v['converged']}, bootstrap "
                                      f"{v['n_boot_ok']} ok / {v['n_boot_failed']} failed"
                                      for k, v in info.items()) + ".", "",
                 "## Coefficients", "", coef.round(3).to_markdown(index=False), "",
                 "![logit](exp1_logit.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:8]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
