"""A prompt-level predictor of the LLM's answers: per-prompt learner evidence + the demo order
(EXPLORATORY; the midterm feedback's "better way to predict behavior").

    uv run python scripts/run_exp1_prompt_predictor.py \
        --fit-behavior results/<val behavior> --behavior results/<test behavior> \
        --theory results/<Exp 1 analysis run (val and test tasks)> \
        --fit-incontext results/<val in-context run> --incontext results/<test in-context run> \
        --fit-prompt-level results/<val prompt-level run> \
        --prompt-level results/<test prompt-level run>

No model is run. P6 (D-023) found that Sorscher's task-level SNR adds a little to the demo order
(+0.012 nats per prompt). This asks whether evidence computed for each prompt from its own
demos does better: the margin of a learner (prototype, nearest exemplar, GCM, recency-weighted)
on the LLM's in-context representations of the demos and query (run_exp1_incontext.py, state
chosen on val), or on neutral representations (run_exp1_prompt_level.py, layer chosen on val).

Probit models of whether the LLM answers correctly (analysis/sequence_theory.py), all with
label intercepts and an intercept per m: order; theory + order; learner; learner + order; theory
+ learner + order. P6's frozen model has no m term, so prompts with no simple label pattern
shared one baseline across m (it overpredicts their error at m = 4 and underpredicts it at
m = 2); it is kept as a reference row. Learner margins are z-scored with the val mean and SD.
The learner is chosen on val by out-of-fold log-likelihood of learner + order (folds =
category pairs); every model is then
fitted on all of val and evaluated once on test. Reported on test: log-likelihood, Brier,
AUROC and answer agreement per prompt; log-likelihood gains with category-bootstrap CIs;
observed vs predicted error by m and pattern answer; task-level rho and absolute error.

**The model's query-blind prior (D-035).** Every behavior run also scored each prompt with its
query replaced by "N/A" (content-free calibration): `cf_margin`, the model's preference for the
correct label from the demos alone, before it sees the query. Like a subject's choice-history
bias measured without a stimulus (Yu & Cohen 2008; Urai et al. 2019), it is a per-prompt
measurement of the sequence prior, finer than the three pattern categories. Models with it
(z-scored with val stats): prior; prior + order; learner + prior + order; theory + prior +
order. The gains say how much of the LLM's behavior is its prior and how much the category
evidence adds beyond it. Prior removal: the LLM's margin minus w x the prior, with w chosen on
val to maximise accuracy, then applied once to test: how much accuracy the prior masks.

Exploratory: designed after the test results (P6) were seen; the choices above are made on val.

Outputs: val_selection.csv, test_scores.csv, gains.csv, params.csv, calibration.csv,
task_link.csv, prompts.parquet, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_prompt_predictor
from run_exp1_sequence_theory import load_prompts
from sklearn.model_selection import GroupKFold

from icl_geometry import io
from icl_geometry.analysis.exp1 import category_resamples, spearman_within
from icl_geometry.analysis.sequence_theory import design_columns, fit_probit, predict, scores
from icl_geometry.plotting import apply_style, save

TASK = ["a", "b", "m"]
INCONTEXT = ["prototype", "exemplar", "gcm_1", "gcm_4", "recency_2"]
NEUTRAL = {"proto_margin": "neutral_prototype", "exemplar_margin": "neutral_exemplar",
           "centroid_margin": "neutral_centroid"}


def add_evidence(df: pd.DataFrame, incontext: str | None, prompt_level: str,
                 behavior: list[str]) -> pd.DataFrame:
    """Learner margins per prompt: neutral (prompt-level run) and, when given, in-context
    (in-context run; runs without demo states, such as 9B test, have none)."""
    pl_dir = io.REPO_ROOT / prompt_level
    if [b.rstrip("/") for b in io.RunConfig.from_yaml(pl_dir / "config.yaml")
            .extra["behavior"]] != [b.rstrip("/") for b in behavior]:
        raise SystemExit(f"{prompt_level} was not run on {behavior}")
    cols = list(NEUTRAL.values())
    if incontext is not None:
        ic_dir = io.REPO_ROOT / incontext
        if io.RunConfig.from_yaml(ic_dir / "config.yaml").extra["run"].rstrip("/") != \
                behavior[0].rstrip("/") or len(behavior) != 1:
            raise SystemExit(f"{incontext} was not run on {behavior}")
        ic = pd.read_parquet(ic_dir / "prompts.parquet", columns=["prompt_id", *INCONTEXT])
        df = df.merge(ic, on="prompt_id", how="left", validate="one_to_one")
        cols = [*INCONTEXT, *cols]
    pl = pd.read_parquet(pl_dir / "prompts.parquet", columns=["prompt_id", *NEUTRAL])
    df = df.merge(pl.rename(columns=NEUTRAL), on="prompt_id", how="left", validate="one_to_one")
    if df[cols].isna().any().any():
        raise SystemExit("prompts without learner margins: the runs don't match")
    return df


def add_prior(df: pd.DataFrame, behavior: list[str]) -> pd.DataFrame:
    """The query-blind prior: the LLM's margin with the query replaced by "N/A" (cf_margin)."""
    if "cf_margin" not in df:
        b = pd.concat([pd.read_parquet(io.REPO_ROOT / r / "behavior.parquet",
                                       columns=["prompt_id", "cf_margin"]) for r in behavior])
        df = df.merge(b, on="prompt_id", how="left", validate="one_to_one")
    if df.cf_margin.isna().any():
        raise SystemExit("prompts without cf_margin: the behavior runs were not calibrated")
    return df.assign(prior=df.cf_margin)


W_GRID = np.round(np.arange(0, 1.51, 0.05), 2)


def prior_removal(fit_df: pd.DataFrame, df: pd.DataFrame) -> tuple:
    """Accuracy of sign(margin - w * prior) by m and pattern answer: w chosen on val (highest
    accuracy over all prompts), reported on test at w = 0, the chosen w and w = 1 (full
    content-free calibration)."""
    acc = [float(((fit_df.margin - w * fit_df.prior) > 0).mean()) for w in W_GRID]
    w_best = float(W_GRID[int(np.argmax(acc))])
    rows = []
    for w in sorted({0.0, w_best, 1.0}):
        d = df.assign(c=(df.margin - w * df.prior) > 0)
        for (m, pa), g in d.groupby(["m", "pattern_answer"]):
            rows.append({"w": w, "m": int(m), "pattern_answer": pa, "n": len(g),
                         "accuracy": float(g.c.mean())})
        for m, g in d.groupby("m"):
            rows.append({"w": w, "m": int(m), "pattern_answer": "all", "n": len(g),
                         "accuracy": float(g.c.mean())})
    curve = pd.DataFrame({"w": W_GRID, "val_accuracy": acc})
    return w_best, pd.DataFrame(rows), curve


def model_specs(learner: str, ms: list[int]) -> dict[str, dict]:
    """Every model has an intercept per m (m_levels); P6's frozen model, which has none, is
    kept as a reference."""
    mm = {"m_levels": ms}
    return {"order": {"order": True} | mm,
            "prior": {"evidence": ("z_prior",)} | mm,
            "prior + order": {"evidence": ("z_prior",), "order": True} | mm,
            f"{learner} + prior + order": {"evidence": (f"z_{learner}", "z_prior"),
                                           "order": True} | mm,
            "theory + prior + order": {"snr": True, "evidence": ("z_prior",),
                                       "order": True} | mm,
            "theory + order": {"snr": True, "order": True} | mm,
            f"{learner}": {"evidence": (f"z_{learner}",)} | mm,
            f"{learner} + order": {"evidence": (f"z_{learner}",), "order": True} | mm,
            f"theory + {learner} + order": {"snr": True, "evidence": (f"z_{learner}",),
                                            "order": True} | mm,
            "P6 model (theory + order, no m term)": {"snr": True, "order": True}}


def loglik(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log1p(-p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-behavior", nargs="+", required=True, help="val behavior run")
    ap.add_argument("--behavior", nargs="+", required=True, help="test behavior run")
    ap.add_argument("--theory", required=True,
                    help="Exp 1 analysis run with val and test tasks (P1's run)")
    ap.add_argument("--fit-incontext", default=None,
                    help="val in-context run (optional, with --incontext)")
    ap.add_argument("--incontext", default=None, help="test in-context run (optional)")
    ap.add_argument("--fit-prompt-level", required=True)
    ap.add_argument("--prompt-level", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--desc", default="prompt-predictor")
    args = ap.parse_args()

    fit_df, fit_src = load_prompts(args.fit_behavior, args.theory, None, None)
    df, src = load_prompts(args.behavior, args.theory, None, fit_src["layer"])
    if fit_src["split"] != "val" or src["split"] == "val":
        raise SystemExit("fit on val, evaluate on another split")
    fit_df = add_prior(add_evidence(fit_df, args.fit_incontext, args.fit_prompt_level,
                                    args.fit_behavior), args.fit_behavior)
    df = add_prior(add_evidence(df, args.incontext, args.prompt_level, args.behavior),
                   args.behavior)
    if (args.fit_incontext is None) != (args.incontext is None):
        raise SystemExit("give both --fit-incontext and --incontext, or neither")
    candidates = [*(INCONTEXT if args.incontext else []), *NEUTRAL.values()]
    for c in [*candidates, "prior"]:  # z-score with the val statistics
        mu, sd = fit_df[c].mean(), fit_df[c].std()
        fit_df[f"z_{c}"], df[f"z_{c}"] = (fit_df[c] - mu) / sd, (df[c] - mu) / sd
    labels = sorted(set(df.correct_label) | set(fit_df.correct_label))
    yv, y = fit_df.correct.to_numpy(float), df.correct.to_numpy(float)

    cfg = io.RunConfig(exp="exp1promptpred", model=df.model.iloc[0],
                       prompt_set=",".join(args.behavior), desc=args.desc,
                       extra=vars(args) | {"theory_layer": fit_src["layer"],
                                           "fit_split": fit_src["split"],
                                           "split": src["split"]})
    with io.Run(cfg) as run:
        # ---------------- 1. choose the learner on val (out of fold) ----------------
        folds = list(GroupKFold(n_splits=args.n_folds).split(fit_df, yv, fit_df.pair))
        ms = sorted(int(m) for m in set(fit_df.m) | set(df.m))
        sel = []
        for c in ["(none: order only)", *candidates]:
            ev = () if c.startswith("(") else (f"z_{c}",)
            X, _ = design_columns(fit_df, labels, order=True, evidence=ev, m_levels=ms)
            p = np.full(len(fit_df), np.nan)
            for tr, te in folds:
                p[te] = predict(X[te], fit_probit(X[tr], yv[tr]), np.zeros(len(te)))
            sel.append({"learner": c, "kind": "in-context" if c in INCONTEXT else
                        ("neutral" if c in NEUTRAL.values() else "-"),
                        "val_oof_loglik": float(loglik(yv, p).mean()),
                        "val_oof_auroc": scores(yv, p)["auroc"]})
        sel = pd.DataFrame(sel)
        sel["gain_over_order"] = sel.val_oof_loglik - sel.val_oof_loglik.iloc[0]
        sel.to_csv(run.path("val_selection.csv"), index=False)
        best = sel.iloc[1:].sort_values("val_oof_loglik", ascending=False).learner.iloc[0]
        ic_sel = sel[sel.kind == "in-context"]
        best_ic = (ic_sel.sort_values("val_oof_loglik", ascending=False).learner.iloc[0]
                   if len(ic_sel) else best)

        # ---------------- 2. fit on val, evaluate on test ----------------
        specs = model_specs(best, ms)
        if best_ic != best:  # also report the best in-context learner
            specs |= {f"{best_ic} + order": {"evidence": (f"z_{best_ic}",), "order": True,
                                             "m_levels": ms}}
        preds, params, converged = {}, [], {}
        for name, spec in specs.items():
            Xv, names = design_columns(fit_df, labels, **spec)
            w, converged[name] = fit_probit(Xv, yv, return_success=True)
            Xt, _ = design_columns(df, labels, **spec)
            preds[name] = predict(Xt, w, np.zeros(len(df)))
            params += [{"model": name, "parameter": n, "estimate": float(v)}
                       for n, v in zip(names, w, strict=True)]
        preds["theory"] = predict(np.zeros((len(df), 0)), np.zeros(0), df.snr.to_numpy(float))
        pd.DataFrame(params).to_csv(run.path("params.csv"), index=False)
        rows = []
        for name, p in preds.items():
            row = {"model": name, **scores(y, p)}
            for m, idx in df.groupby("m").indices.items():
                row[f"loglik_m{m}"] = scores(y[idx], p[idx])["loglik"]
            rows.append(row)
        sc = pd.DataFrame(rows)
        sc.to_csv(run.path("test_scores.csv"), index=False)

        ll = {k: loglik(y, p) for k, p in preds.items()}
        resamples = list(category_resamples(df, args.n_boot))

        def gain(full, base):
            d = ll[full] - ll[base]
            boots = np.array([d[i].mean() for i in resamples])
            return {"full": full, "base": base, "gain": float(d.mean()),
                    "ci_low": float(np.percentile(boots, 2.5)),
                    "ci_high": float(np.percentile(boots, 97.5)),
                    "p_le_0": float((1 + np.sum(boots <= 0)) / (1 + len(boots)))}

        comps = [(f"{best} + order", "order"), (f"{best} + order", "theory + order"),
                 ("theory + order", "order"), (f"theory + {best} + order", f"{best} + order"),
                 (f"theory + {best} + order", "theory + order"),
                 (f"{best} + order", "P6 model (theory + order, no m term)")]
        if best_ic != best:
            comps.append((f"{best_ic} + order", "theory + order"))
        comps += [("prior + order", "order"), ("prior + order", f"{best} + order"),
                  (f"{best} + prior + order", "prior + order"),
                  ("theory + prior + order", "prior + order")]
        gains = pd.DataFrame([gain(a, b) for a, b in comps])
        gains.to_csv(run.path("gains.csv"), index=False)
        w_best, removal, curve = prior_removal(fit_df, df)
        removal.to_csv(run.path("prior_removal.csv"), index=False)
        curve.to_csv(run.path("prior_removal_val_curve.csv"), index=False)

        cal = df[["m", "pattern_answer"]].assign(observed_error=1 - y)
        for k, p in preds.items():
            cal[f"predicted_error_{k}"] = 1 - p
        cal = cal.groupby(["m", "pattern_answer"]).agg(
            n=("observed_error", "size"),
            **{c: (c, "mean") for c in cal.columns if "error" in c}).reset_index()
        cal.to_csv(run.path("calibration.csv"), index=False)

        t = df[[*TASK, "soft_error", "error"]].copy()
        for k, p in preds.items():
            t[f"pred_{k}"] = 1 - p
        t = t.groupby(TASK).mean().reset_index()
        link = pd.DataFrame([{"model": k,
                              "rho_within_m_soft_error": spearman_within(t, f"pred_{k}",
                                                                         "soft_error"),
                              "mae_error": float(np.mean(np.abs(t[f"pred_{k}"] - t.error)))}
                             for k in preds])
        link.to_csv(run.path("task_link.csv"), index=False)
        io.write_parquet(df[["prompt_id", *TASK, "pattern_answer", "correct"]].assign(
            **{f"p_{k}": p for k, p in preds.items()}), run.path("prompts.parquet"))

        summary = {"exploratory": True, "fit_split": fit_src["split"], "split": src["split"],
                   "theory_layer": fit_src["layer"], "selected_learner": best,
                   "best_incontext_learner": best_ic, "n_prompts": len(df),
                   "n_fit_prompts": len(fit_df), "converged": converged,
                   "test_scores": sc.set_index("model").to_dict("index"),
                   "gains": gains.to_dict("records"),
                   "prior_removal": {"w_from_val": w_best,
                                     "test": removal.to_dict("records")},
                   "task_link": link.set_index("model").to_dict("index")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_prompt_predictor({"promptpred": run.dir}), run.path("exp1_prompt_predictor.png"))

        def md(x, nd=4):
            return x.round(nd).to_markdown(index=False)

        lines = [
            f"# Experiment 1: a prompt-level predictor of the LLM's answers ({cfg.model})", "",
            "**EXPLORATORY: designed after P6's test result was seen.** Learner and every "
            f"parameter chosen and fitted on {fit_src['split']} "
            f"({', '.join(f'`{b}`' for b in args.fit_behavior)}, {len(fit_df)} prompts); "
            f"evaluated once on {src['split']} ({', '.join(f'`{b}`' for b in args.behavior)}, "
            f"{len(df)} prompts). Theory SNR: `{args.theory}`, layer {fit_src['layer']}. "
            f"In-context margins: `{args.fit_incontext}` -> `{args.incontext}`; neutral "
            f"margins: `{args.fit_prompt_level}` -> `{args.prompt_level}`.", "",
            "## 1. Choosing the learner (val, out of fold over category pairs)", "",
            md(sel), "", f"Selected: **{best}** (best in-context learner: {best_ic}).", "",
            "## 2. Test: predicting whether the LLM answers correctly", "", md(sc), "",
            "Log-likelihood gains per prompt (nats; category-bootstrap 95% CI, p = share of "
            "bootstrap gains <= 0):", "", md(gains), "",
            f"Converged (largest gradient below 1e-6 per prompt): {converged}.", "",
            "## The query-blind prior", "",
            "`prior` = the LLM's margin with the query replaced by \"N/A\" (its answer from the "
            "demos alone). Accuracy when w x prior is subtracted from the LLM's margin, w chosen "
            f"on val: **w = {w_best}** (w = 1 is full content-free calibration):", "",
            md(removal.pivot_table(index=["m", "pattern_answer"], columns="w",
                                   values="accuracy").reset_index(), 3), "",
            "## 3. Calibration: observed vs predicted error by m and pattern answer", "",
            md(cal, 3), "", "## 4. Task level", "", md(link, 3), "",
            "## Parameters (fitted on val)", "", md(pd.DataFrame(params), 3), "",
            "![predictor](exp1_prompt_predictor.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:40]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
