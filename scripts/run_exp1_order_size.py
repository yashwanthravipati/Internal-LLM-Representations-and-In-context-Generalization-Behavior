"""D-038 part B: how large is the bias each label order causes? Cross-validated over the 70 new
m = 4 orders (EXPLORATORY, post hoc; no model is run).

    uv run python scripts/run_exp1_order_size.py --behavior results/<70-order behavior run>

The frozen observer (D-037) ranked the 70 orders of the post-freeze prompt set correctly but
compressed their range (predicted accuracy 0.85-0.91, observed 0.54-0.97): its m = 4 prior
weights were estimated from the six m = 4 orders of the main val set. Here the size of the
order effect is re-estimated from the 70 orders themselves, always predicting an order from a fit
that never saw it (leave one order out), so every number below is out of sample for the order
(the items are shared across orders, and only global weights are fitted).

1. **Bias in the model's own units.** Per order, the model's mean log-odds toward the label
   set's first word, predicted from the frozen DBM prior (mean per order) by a linear map fitted
   on the other 69 orders. Reported against the frozen prior taken as is, and against the same
   map from the model's measured content-free ("N/A") prior, which needs extra model runs.
2. **Accuracy.** Observers of P(correct), each refitted on 69 orders and scored on the 70th:
   - `frozen`: the D-037 Bayesian observer, no refit;
   - `frozen + level`: the frozen logit plus one refitted intercept (recalibration only);
   - `prior weight` (primary): the frozen evidence and label-word terms as a fixed offset, with
     the sequence prior Q (the frozen DBM's sequence part, signed toward the correct label)
     given one refitted weight, plus an intercept;
   - `all m = 4 weights`: Q, E, the label-word terms and the intercept all refitted.
   Per order: Pearson and Spearman of predicted vs observed accuracy, the calibration slope
   (observed on predicted; 1 = right size), mean absolute error and the predicted range, with
   95% intervals from resampling orders. Per prompt: out-of-fold log-likelihood, gains over the
   frozen observer with category-bootstrap intervals.

Needs a clean tree and the committed frozen observer spec, like the D-037 test modes (the data
were already seen in D-037's 6b; this analysis is labelled exploratory).

Reading the per-order metrics: an intercept refitted without the held-out order moves against
that order's own accuracy (leaving out a low order raises the intercept, and vice versa), so
every model with a refitted intercept is penalised in the per-order correlations and slope; for
`frozen + level`, whose only refitted term is the intercept, this is all that changes. The
prompt-level log-likelihood gain is the fair comparison between models.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import run_exp1_observer as ro
from make_figures import order_size
from run_exp1_lens_observer import json_safe
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr

from icl_geometry import io
from icl_geometry.analysis import observer as ob
from icl_geometry.analysis.exp1 import category_resamples
from icl_geometry.plotting import apply_style, save

PRIMARY = "prior weight"


def leave_one_group_out(fit, predict, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions: for each group, `fit(train_mask)` on the other groups and
    `predict(params, test_mask)` on it."""
    out = np.full(len(groups), np.nan)
    for g in np.unique(groups):
        te = groups == g
        out[te] = predict(fit(~te), te)
    return out


def logistic_models(f: dict, y: np.ndarray, w_frozen: np.ndarray, spec: dict
                    ) -> dict[str, tuple]:
    """name -> (design X, offset) of each refitted observer on the m = 4 prompts."""
    w = dict(zip(ro.BAYES_NAMES, w_frozen, strict=True))
    one = np.ones(len(y))
    Q = ro.sequence_signal(f, spec)
    frozen_logit = ro.design("bayesian", f) @ w_frozen
    fixed = w["w_evidence_m4"] * f["E"] + w["b_label"] * f["s"] + w["b_label_zip_zap"] * f["sz"]
    return {"frozen + level": (one[:, None], frozen_logit),
            PRIMARY: (np.column_stack([Q, one]), fixed),
            "all m = 4 weights": (np.column_stack([Q, f["E"], f["s"], f["sz"], one]),
                                  np.zeros(len(y)))}


def oof_probabilities(f: dict, y: np.ndarray, w_frozen: np.ndarray, spec: dict,
                      groups: np.ndarray) -> dict[str, np.ndarray]:
    out = {"frozen": expit(ro.design("bayesian", f) @ w_frozen)}
    for name, (X, off) in logistic_models(f, y, w_frozen, spec).items():
        out[name] = leave_one_group_out(
            lambda tr, X=X, off=off: ob.fit_logistic(X[tr], y[tr], off[tr]),
            lambda prm, te, X=X, off=off: expit(X[te] @ prm + off[te]), groups)
    return out


def full_fit_weights(f: dict, y: np.ndarray, w_frozen: np.ndarray, spec: dict
                     ) -> dict[str, list]:
    """Each refitted observer's weights on all 70 orders (descriptive)."""
    return {name: ob.fit_logistic(X, y, off).tolist()
            for name, (X, off) in logistic_models(f, y, w_frozen, spec).items()}


def loo_linear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out predictions of y from x by least squares (y = a + b x)."""
    out = np.empty(len(x))
    for i in range(len(x)):
        k = np.arange(len(x)) != i
        b, a = np.polyfit(x[k], y[k], 1)
        out[i] = a + b * x[i]
    return out


def order_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    slope, intercept = np.polyfit(pred, obs, 1) if np.ptp(pred) > 0 else (np.nan, np.nan)
    return {"pearson": float(pearsonr(pred, obs)[0]) if np.ptp(pred) > 0 else np.nan,
            "spearman": float(spearmanr(pred, obs)[0]),
            "calibration_slope": float(slope), "calibration_intercept": float(intercept),
            "mae": float(np.mean(np.abs(pred - obs))),
            "rmse": float(np.sqrt(np.mean((pred - obs) ** 2))),
            "r2": float(1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)),
            "pred_min": float(pred.min()), "pred_max": float(pred.max()),
            "obs_min": float(obs.min()), "obs_max": float(obs.max())}


def order_bootstrap(pred: np.ndarray, obs: np.ndarray, n_boot: int, seed: int = 0
                    ) -> dict[str, tuple[float, float]]:
    """95% intervals of the order-level metrics, resampling orders."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(pred), len(pred))
        if np.ptp(pred[i]) > 0 and np.ptp(obs[i]) > 0:
            draws.append(order_metrics(pred[i], obs[i]))
    d = pd.DataFrame(draws)
    return {k: (float(d[k].quantile(0.025)), float(d[k].quantile(0.975)))
            for k in ("pearson", "spearman", "calibration_slope", "mae", "r2")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", required=True, help="behavior run on the 70-order prompt set")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true",
                    help="report even if the tree is not clean (labelled NOT FROZEN)")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()

    frozen, problems = ro.frozen_spec_or_exit(dry_run=True)
    info = frozen.get("new_prompt_predictions") or {}
    ps = io.RunConfig.from_yaml(io.REPO_ROOT / args.behavior / "config.yaml").prompt_set
    if io.prompt_set_hash(io.read_jsonl(io.REPO_ROOT / ps)) != info.get("prompt_set_hash"):
        problems.append("the behavior run's prompt set is not the frozen 70-order set")
    if problems and not args.dry_run:
        raise SystemExit("refusing: " + "; ".join(problems)
                         + " (--dry-run reports anyway, labelled NOT FROZEN)")
    spec = frozen["models"][args.model]
    df, _ = ro.load_runs([args.behavior], None)
    if set(df.m) != {4} or set(df.split) == {"val"}:
        raise SystemExit("expects the m = 4 test prompts of the 70-order set")
    ev = ro.Evidence(args.model, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    f = ro.features(df, spec)
    y = df.correct.to_numpy(float)
    w_frozen = np.asarray(spec["params"]["bayesian"])
    groups = df.seq.to_numpy()

    # 1. bias in the model's units, per order
    per = (df.assign(pred_prior=f["prior_first"])
           .groupby("seq").agg(n=("correct", "size"), predicted_prior=("pred_prior", "mean"),
                               measured_prior=("cf_first", "mean"),
                               model_logodds=("margin_first", "mean"),
                               accuracy=("correct", "mean")).reset_index())
    obs_b = per.model_logodds.to_numpy()
    per["bias_frozen_as_is"] = per.predicted_prior
    per["bias_dbm_loo"] = loo_linear(per.predicted_prior.to_numpy(), obs_b)
    per["bias_na_prior_loo"] = loo_linear(per.measured_prior.to_numpy(), obs_b)
    bias_rows = []
    for name, col in (("frozen DBM prior, as is", "bias_frozen_as_is"),
                      ("frozen DBM prior, rescaled (LOO)", "bias_dbm_loo"),
                      ("measured N/A prior, rescaled (LOO)", "bias_na_prior_loo")):
        p = per[col].to_numpy()
        ci = order_bootstrap(p, obs_b, args.n_boot)
        bias_rows.append({"target": "model log-odds (first label)", "predictor": name,
                          **order_metrics(p, obs_b),
                          **{f"{k}_ci": v for k, v in ci.items()}})
    scale = np.polyfit(per.predicted_prior, obs_b, 1)

    # 2. accuracy, per order and per prompt
    probs = oof_probabilities(f, y, w_frozen, spec, groups)
    ll = {k: ob.loglik(y, v) for k, v in probs.items()}
    for k, v in probs.items():
        per = per.merge(pd.DataFrame({"seq": groups, k: v}).groupby("seq")[k].mean()
                        .rename(f"acc_{k}").reset_index(), on="seq")
    obs_a = per.accuracy.to_numpy()
    acc_rows = []
    for k in probs:
        p = per[f"acc_{k}"].to_numpy()
        ci = order_bootstrap(p, obs_a, args.n_boot)
        acc_rows.append({"target": "accuracy", "predictor": k, **order_metrics(p, obs_a),
                         **{f"{q}_ci": v for q, v in ci.items()},
                         "prompt_loglik": float(ll[k].mean())})
    resamples = list(category_resamples(df, args.n_boot))
    gains = []
    for k in probs:
        if k == "frozen":
            continue
        d = ll[k] - ll["frozen"]
        boots = np.array([d[i].mean() for i in resamples])
        gains.append({"model": k, "base": "frozen", "gain": float(d.mean()),
                      "ci_low": float(np.percentile(boots, 2.5)),
                      "ci_high": float(np.percentile(boots, 97.5))})
    weights = full_fit_weights(f, y, w_frozen, spec)
    metrics = pd.DataFrame(bias_rows + acc_rows)

    cfg = io.RunConfig(exp="exp1ordersize", model=args.model, prompt_set=args.behavior,
                       desc=args.desc or "order-size-loo", extra=vars(args))
    with io.Run(cfg) as run:
        per.to_csv(run.path("orders.csv"), index=False)
        metrics.to_csv(run.path("metrics.csv"), index=False)
        pd.DataFrame(gains).to_csv(run.path("gains.csv"), index=False)
        summary = {"exploratory": True, "post_hoc": True, "decision": "D-038",
                   "frozen": not problems, "problems": problems, "behavior": args.behavior,
                   "observer_spec": spec.get("fit_run"), "primary": PRIMARY,
                   "n_orders": len(per), "n_prompts": len(df), "n_boot": args.n_boot,
                   "dbm_to_model_logodds_fit": {"slope": float(scale[0]),
                                                "intercept": float(scale[1])},
                   "full_fit_weights": weights, "metrics": metrics.to_dict("records"),
                   "gains": gains}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        apply_style()
        save(order_size({"ordersize": run.dir}), run.path("order_size.png"))
        show = ["target", "predictor", "pearson", "pearson_ci", "spearman", "calibration_slope",
                "calibration_slope_ci", "mae", "mae_ci", "r2", "pred_min", "pred_max",
                "obs_min", "obs_max"]
        m = metrics.copy()
        for c in ("pearson_ci", "calibration_slope_ci", "mae_ci"):
            m[c] = m[c].map(lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]")
        lines = [f"# Size of the order bias over the 70 new orders ({args.model})", "",
                 "**EXPLORATORY, POST HOC (D-038 part B).** "
                 + ("" if not problems else "**NOT FROZEN:** " + "; ".join(problems) + ". ")
                 + "Every prediction of an order comes from a fit on the other 69 orders "
                 "(leave one order out). Intervals: resampling orders (order metrics), category "
                 f"bootstrap (prompt log-likelihood gains); {args.n_boot} draws. A refitted "
                 "intercept moves against the held-out order, which penalises the per-order "
                 "metrics of every refitted model (most visibly `frozen + level`); the prompt "
                 "log-likelihood gain is the fair comparison.", "",
                 m[show + (["prompt_loglik"] if "prompt_loglik" in m else [])].round(3)
                 .to_markdown(index=False), "",
                 "## Prompt log-likelihood gain over the frozen observer", "",
                 pd.DataFrame(gains).round(4).to_markdown(index=False), "",
                 f"DBM prior -> model log-odds (all 70 orders): slope {scale[0]:.3f}, "
                 f"intercept {scale[1]:.3f}.", "",
                 "Weights refitted on all 70 orders (descriptive): "
                 + json.dumps({k: [round(x, 3) for x in v] for k, v in weights.items()}), "",
                 "![order size](order_size.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:12]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
