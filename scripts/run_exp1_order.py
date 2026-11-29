"""T-026: demo-order effects in Exp 1, and the theory comparison with them removed (EXPLORATORY).

    uv run python scripts/run_exp1_order.py --behavior results/<exp1 behavior run> \
        --prompt-level results/<T-025 run on it> --exp1 results/<Exp 1 analysis run on it>

No model is run. Reads the behavior run and its prompts, the per-prompt learner margins of the
prompt-level run (T-025; neutral reps at its layer) and the per-task theory error of the Exp 1
analysis run (at its selected layer). See analysis/order.py for the terms.

1. Order effects: accuracy by m x pattern x pattern answer, and for animate vs inanimate pairs
   (the midterm feedback asked whether easy contrasts fail too).
2. The gap: LLM accuracy vs the prototype learner on the prompt's own demos and vs the theory.
3. Predicting the LLM's margin per prompt: out-of-fold R^2 (folds = category pairs) of nested
   linear models: base (m, label), + order, + learner margins, + both, + interactions.
4. Theory vs task error, raw and order-adjusted: the D-016 statistic and its noise ceiling.

Everything here is exploratory: the analysis was designed after seeing the val behavior, and
the learner and theory layers were selected on the same data.

Outputs: order_effects.csv, easy_pairs.csv, gap.csv, predictors_cv.csv, sensitivity.csv,
theory_link.csv, prompts.parquet, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_order
from run_exp1_analysis import load_behavior
from sklearn.metrics import r2_score

from icl_geometry import io
from icl_geometry.analysis.exp1 import (
    _merged,
    category_permutation_null,
    category_resamples,
    spearman,
    spearman_by,
    spearman_within,
    split_half_frame,
)
from icl_geometry.analysis.order import (
    add_order_columns,
    cv_predictions,
    design,
    order_adjusted,
    pair_type,
    pattern_effect,
    prediction_scores,
)
from icl_geometry.analysis.prompt_level import MARGINS
from icl_geometry.plotting import apply_style, save

TASK = ["a", "b", "m"]


def cell_cis(df: pd.DataFrame, by: list[str], y: str, n_boot: int) -> pd.DataFrame:
    """Mean of y per cell with a category-bootstrap 95% CI (prompts share categories)."""
    df = df[[*by, y, "a", "b"]]
    point = df.groupby(by)[y].agg(["mean", "size"])
    draws = [df.iloc[i].groupby(by)[y].mean() for i in category_resamples(df, n_boot)]
    boot = pd.concat(draws, axis=1)
    out = point.rename(columns={"mean": "accuracy" if y == "correct" else y, "size": "n"})
    out["ci_low"] = boot.quantile(0.025, axis=1)
    out["ci_high"] = boot.quantile(0.975, axis=1)
    return out.reset_index()


def r2_gain_ci(y: np.ndarray, p1: np.ndarray, p0: np.ndarray, df: pd.DataFrame,
               n_boot: int) -> tuple[float, float]:
    gains = [r2_score(y[i], p1[i]) - r2_score(y[i], p0[i])
             for i in category_resamples(df, n_boot)]
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def rho_ci(t: pd.DataFrame, x: str, y: str, n_boot: int) -> tuple[float, float]:
    vals = [spearman_within(t.iloc[i], x, y) for i in category_resamples(t, n_boot)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", nargs="+", required=True, help="Exp 1 behavior run dirs")
    ap.add_argument("--prompt-level", required=True, help="T-025 run on the same behavior")
    ap.add_argument("--exp1", required=True, help="Exp 1 analysis run on the same behavior")
    ap.add_argument("--measure", default="soft_error", help="task error measure (D-016)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--desc", default="order")
    args = ap.parse_args()
    err = args.measure

    prompts, beh = load_behavior(args.behavior)
    df = _merged(prompts[prompts.experiment == "exp1"], beh).reset_index(drop=True)
    df = add_order_columns(df)
    df["pair_type"] = [pair_type(s, r) for s, r in zip(df.superordinates, df.related,
                                                        strict=True)]

    # learner margins (T-025) at its layer
    pl_dir = io.REPO_ROOT / args.prompt_level
    pl_cfg = io.RunConfig.from_yaml(pl_dir / "config.yaml")
    def norm(paths):
        return sorted(str(p).rstrip("/") for p in paths)

    if norm(pl_cfg.extra["behavior"]) != norm(args.behavior):
        raise SystemExit(f"{args.prompt_level} was run on {pl_cfg.extra['behavior']}")
    pl_layer = json.loads((pl_dir / "summary.json").read_text())["selected_layer"]
    mg = pd.read_parquet(pl_dir / "prompts.parquet", columns=["prompt_id", *MARGINS])
    df = df.merge(mg, on="prompt_id", how="left", validate="one_to_one")
    if df[list(MARGINS)].isna().any().any():
        raise SystemExit("prompts without learner margins: the runs don't match")

    # theory error per task (Exp 1 analysis run, its selected layer, this split)
    ex_dir = io.REPO_ROOT / args.exp1
    ex_layer = json.loads((ex_dir / "summary.json").read_text())["selected_layer"]
    split = df.split.unique()
    if len(split) != 1:
        raise SystemExit(f"behavior spans several splits: {split}")
    th = pd.read_parquet(ex_dir / "tasks.parquet")
    th = th[(th.layer == ex_layer) & (th.split == split[0])]
    df = df.merge(th[[*TASK, "theory_error", err]].rename(columns={err: "_check"}),
                  on=TASK, how="left", validate="many_to_one")
    task_err = df.groupby(TASK)[err].transform("mean")
    if df.theory_error.isna().any() or not np.allclose(task_err, df._check):
        raise SystemExit(f"{args.exp1} does not match this behavior run")
    df = df.drop(columns="_check")

    cfg = io.RunConfig(exp="exp1order", model=df.model.iloc[0],
                       prompt_set=",".join(args.behavior), desc=args.desc,
                       extra=vars(args) | {"learner_layer": pl_layer, "theory_layer": ex_layer,
                                           "split": split[0]})
    with io.Run(cfg) as run:
        nb = args.n_boot
        # ---------------- 1. order effects ----------------
        eff = cell_cis(df, ["m", "pattern", "pattern_answer"], "correct", nb)
        eff.to_csv(run.path("order_effects.csv"), index=False)
        easy = pd.concat([
            cell_cis(df, ["pair_type", "m"], "correct", nb).assign(pattern_answer="all"),
            cell_cis(df, ["pair_type", "m", "pattern_answer"], "correct", nb)],
            ignore_index=True)
        easy.to_csv(run.path("easy_pairs.csv"), index=False)
        m0 = int(df.m.min())
        pe = pattern_effect(df, m0, n_perm=args.n_perm)  # D-023 P2
        share = df.groupby("m").pattern.value_counts(normalize=True).unstack().round(3)
        per_task = (df[df.m == df.m.min()].groupby(TASK).pattern.value_counts().unstack()
                    .fillna(0).describe().loc[["mean", "min", "max"]])

        # ---------------- 2. the gap ----------------
        df["learner_correct"] = (df.proto_margin > 0).astype(float)
        df["theory_correct"] = 1 - df.theory_error
        gap = (df.groupby(["m", "pattern_answer"])
               [["correct", "learner_correct", "theory_correct"]].mean()
               .rename(columns={"correct": "llm_accuracy",
                                "learner_correct": "prototype_accuracy",
                                "theory_correct": "theory_accuracy"}))
        gap["n"] = df.groupby(["m", "pattern_answer"]).size()
        allm = (df.groupby("m")[["correct", "learner_correct", "theory_correct"]].mean()
                .set_axis(["llm_accuracy", "prototype_accuracy", "theory_accuracy"], axis=1))
        allm["n"] = df.groupby("m").size()
        gap = pd.concat([gap.reset_index(),
                         allm.reset_index().assign(pattern_answer="all")], ignore_index=True)
        gap.to_csv(run.path("gap.csv"), index=False)

        # ---------------- 3. predicting the LLM's margin ----------------
        sets = design(df, list(MARGINS))
        pred = cv_predictions(df, "margin", sets, n_folds=args.n_folds)
        y, correct = df.margin.to_numpy(), df.correct.to_numpy()
        rows = []
        for name in sets:
            p = pred[name].to_numpy()
            row = {"features": name, **prediction_scores(y, correct, p)}
            for m, idx in df.groupby("m").indices.items():
                s = prediction_scores(y[idx], correct[idx], p[idx])
                row |= {f"r2_m{m}": s["r2"], f"answer_agreement_m{m}": s["answer_agreement"]}
            rows.append(row)
        cv = pd.DataFrame(rows)
        gains = {}
        for added, full, base in (("order", "order + geometry", "geometry"),
                                  ("geometry", "order + geometry", "order"),
                                  ("geometry alone", "geometry", "base"),
                                  ("interactions", "order x geometry", "order + geometry")):
            lo, hi = r2_gain_ci(y, pred[full].to_numpy(), pred[base].to_numpy(), df, nb)
            gains[added] = {"full": full, "base": base,
                            "gain": float(cv.set_index("features").r2[full]
                                          - cv.set_index("features").r2[base]),
                            "ci95": [lo, hi]}
        cv.to_csv(run.path("predictors_cv.csv"), index=False)
        majority = {int(m): float(max(g.correct.mean(), 1 - g.correct.mean()))
                    for m, g in df.groupby("m")}

        sens = pd.DataFrame([{"m": m, "pattern": p, "n": len(g),
                              "rho_proto_margin": spearman(g.proto_margin, g.margin),
                              "rho_centroid_margin": spearman(g.centroid_margin, g.margin),
                              "rho_exemplar_margin": spearman(g.exemplar_margin, g.margin)}
                             for (m, p), g in df.groupby(["m", "pattern"]) if len(g) >= 20])
        sens.to_csv(run.path("sensitivity.csv"), index=False)

        # ---------------- 4. theory vs task error, raw and order-adjusted ----------------
        adj = f"{err}_adj"
        df[adj] = order_adjusted(df, err)
        tasks = df.groupby(TASK)[[err, adj, "theory_error"]].mean().reset_index()
        link = []
        for meas, label in ((err, "raw"), (adj, "order-adjusted")):
            lo, hi = rho_ci(tasks, "theory_error", meas, nb)
            null = category_permutation_null(tasks, "theory_error", meas, n_perm=args.n_perm)
            ceil = split_half_frame(df, meas)
            link.append({"measure": label, "column": meas,
                         "rho": spearman_within(tasks, "theory_error", meas),
                         "ci_low": lo, "ci_high": hi,
                         "null_95pct": float(np.percentile(null, 95)),
                         **{f"rho_m{m}": r for m, r in
                            spearman_by(tasks, "theory_error", meas).items()},
                         "reliability": ceil["reliability"], "rho_ceiling": ceil["rho_ceiling"],
                         **{f"split_half_m{m}": r for m, r in ceil["split_half_by_m"].items()}})
        link = pd.DataFrame(link)
        link.to_csv(run.path("theory_link.csv"), index=False)

        keep = ["prompt_id", *TASK, "seq", "pattern", "pattern_answer", "pair_type", err, adj]
        io.write_parquet(df[keep], run.path("prompts.parquet"))

        e0 = eff[eff.m == m0].set_index(["pattern", "pattern_answer"])
        summary = {
            "exploratory": True, "split": split[0], "measure": err,
            "learner_layer": pl_layer, "theory_layer": ex_layer, "n_prompts": len(df),
            "n_tasks": int(tasks.shape[0]),
            "pattern_share_by_m": {int(m): r.to_dict() for m, r in share.iterrows()},
            "alternating_breaks_accuracy_m_min": float(e0.loc[("alternating", "breaks"),
                                                              "accuracy"]),
            "alternating_continues_accuracy_m_min": float(e0.loc[("alternating", "continues"),
                                                                 "accuracy"]),
            "r2": cv.set_index("features").r2.to_dict(),
            "answer_agreement": cv.set_index("features").answer_agreement.to_dict(),
            "pattern_effect": pe, "majority_baseline_by_m": majority, "r2_gains": gains,
            "theory_link": link.drop(columns="column").to_dict("records"),
        }
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))

        apply_style()
        save(exp1_order({"order": run.dir}), run.path("exp1_order.png"))

        def md(t, nd=3):
            return t.round(nd).to_markdown(index=False)

        r_raw, r_adj = link.iloc[0], link.iloc[1]
        lines = [
            f"# Experiment 1: demo-order effects ({cfg.model})", "",
            "**EXPLORATORY (T-026): designed after seeing the val behavior; learner and theory "
            "layers selected on the same data.**", "",
            f"Behavior: {', '.join(f'`{b}`' for b in args.behavior)} ({split[0]}, {len(df)} "
            f"prompts, {summary['n_tasks']} tasks). Learner margins: `{args.prompt_level}` "
            f"(layer {pl_layer}). Theory error: `{args.exp1}` (layer {ex_layer}). 95% CIs: "
            "bootstrap over categories.", "",
            "Label sequence = demo labels in order, 1 = the query's correct label. Pattern: "
            "alternating (switches at every demo), blocked (one switch), other. Pattern answer: "
            "whether the correct label continues an alternating or blocked sequence.", "",
            "## 1. Accuracy by demo order", "",
            "Share of prompts per pattern:", "", share.reset_index().to_markdown(index=False), "",
            f"Prompts per task at m = {m0}, by pattern (orders are drawn at random, so the mix "
            "differs between tasks):", "", per_task.round(1).reset_index()
            .to_markdown(index=False), "",
            md(eff), "",
            f"Order effect at m = {m0} (accuracy when the answer continues an alternating or "
            f"blocked sequence minus when it breaks one; D-023 P2): {pe['difference']:+.3f}, "
            f"one-sided within-task permutation p = {pe['p_one_sided']:.4f} ({pe['n']} prompts).",
            "",
            "### Easy contrasts (midterm feedback): animate vs inanimate pairs", "",
            md(easy.sort_values(["pair_type", "m", "pattern_answer"])), "",
            "## 2. The gap: LLM vs prototype learner vs theory", "",
            "Prototype accuracy: the nearest-prototype learner on the prompt's own demos in "
            "neutral reps (sign of `proto_margin`). Theory accuracy: 1 - Eq. 1 error of the "
            "prompt's task.", "",
            md(gap), "",
            "## 3. Predicting the LLM's margin per prompt", "",
            f"Linear models, out-of-fold over {args.n_folds} folds of category pairs. Base = m "
            "and the correct label; order = one column per (m, label sequence); geometry = "
            "prototype, nearest-exemplar and category-centroid margins; interactions = each "
            "margin x pattern. Answer agreement = how often the sign of the prediction matches "
            f"whether the LLM was right (majority baseline: {majority}).", "",
            md(cv), "",
            "R^2 gains (category-bootstrap 95% CI): " + "; ".join(
                f"{k}: {v['gain']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
                f"({v['full']} vs {v['base']})" for k, v in gains.items()) + ".", "",
            "Spearman rho of the LLM margin with each learner margin, within m and pattern:",
            "", md(sens), "",
            "## 4. Theory vs task error, raw and order-adjusted", "",
            f"Order-adjusted {err}: each prompt's value minus the mean over prompts with the same "
            "m and label sequence in other category pairs (plus the mean at that m). Primary "
            "statistic as in D-016 (Spearman rho within m with Eq. 1 error); ceiling = sqrt of "
            "the split-half reliability.", "",
            md(link.drop(columns="column")), "",
            f"Raw: rho = {r_raw.rho:.3f} [{r_raw.ci_low:.3f}, {r_raw.ci_high:.3f}], ceiling "
            f"{r_raw.rho_ceiling:.3f}. Order-adjusted: rho = {r_adj.rho:.3f} "
            f"[{r_adj.ci_low:.3f}, {r_adj.ci_high:.3f}], ceiling {r_adj.rho_ceiling:.3f}.", "",
            "![order](exp1_order.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
