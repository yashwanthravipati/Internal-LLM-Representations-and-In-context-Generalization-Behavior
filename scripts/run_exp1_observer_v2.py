"""D-039 part A: freeze the refined observer (observer v2, D-038 part B) and test it once on new
prompts (EXPLORATORY confirmation; no model is run here).

    # 1. fit v2 on the 70-order set and write its predictions for the new prompt set; commit both
    uv run python scripts/run_exp1_observer_v2.py --mode freeze \
        --fit-behavior results/<70-order behavior run> --new-prompts data/prompts/<new set>.jsonl
    # 2. after the new set's behavior run, score once (needs the committed freeze, a clean tree)
    uv run python scripts/run_exp1_observer_v2.py --mode test --behavior results/<new run>

Observer v2 is the frozen D-037 Bayesian observer of the 2B model with its m = 4 prior part
replaced as in D-038 part B (`run_exp1_order_size.PRIMARY`): the frozen evidence and label-word
terms are kept as an offset, and the sequence prior Q (the frozen DBM's sequence part, signed
toward the correct label) gets one weight and an intercept, fitted on all 70 orders of the first
70-order set. Its bias map (the model's mean log-odds toward the first label word per order,
linear in the frozen DBM prior) is fitted on the same orders.

Frozen in `configs/observer_v2_frozen.yaml`; the predictions per order for the new prompt set
in `docs/predictions/observer_v2_<set>.csv`. The D-039 criteria (test mode):

* C1: per order, Pearson r between v2's predicted and the observed accuracy, 95% interval
  (resampling orders) above 0, and above v1's r (paired interval of r_v2 - r_v1 above 0);
* C2: per prompt, the log-likelihood of v2 over v1, category-bootstrap interval above 0;
* C3: per order, v2's predicted bias (the model's mean first-label log-odds) has a smaller mean
  absolute error than a constant at the first set's mean bias (paired interval of the
  difference below 0). The calibration slopes are reported.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import run_exp1_observer as ro
import yaml
from run_exp1_lens_observer import json_safe
from run_exp1_order_size import PRIMARY, logistic_models, order_metrics
from scipy.special import expit

from icl_geometry import io
from icl_geometry.analysis import observer as ob
from icl_geometry.analysis.exp1 import category_resamples

FROZEN_V2 = "configs/observer_v2_frozen.yaml"
MODEL = "Qwen/Qwen3.5-2B-Base"


def prepare(df: pd.DataFrame, spec: dict) -> dict:
    """Features of the frozen observer for df (adds df.llr and df.proto)."""
    ev = ro.Evidence(MODEL, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    return ro.features(df, spec)


def v2_logit(f: dict, spec: dict, v2: dict) -> np.ndarray:
    """Observer v2's logit P(correct) for m = 4 prompts."""
    X, off = logistic_models(f, np.zeros(len(f["s"])), np.asarray(spec["params"]["bayesian"]),
                             spec)[PRIMARY]
    return X @ np.array([v2["w_Q"], v2["intercept"]]) + off


def per_order(df: pd.DataFrame, f: dict, p_v1: np.ndarray, p_v2: np.ndarray, v2: dict
              ) -> pd.DataFrame:
    """Per label order: predicted prior, v2's predicted bias and both predicted accuracies, with
    the observed values when df has behavior."""
    d = df.assign(prior=f["prior_first"], p_v1=p_v1, p_v2=p_v2)
    agg = {"n": ("prior", "size"), "predicted_prior_first": ("prior", "mean"),
           "predicted_accuracy_v1": ("p_v1", "mean"), "predicted_accuracy_v2": ("p_v2", "mean")}
    if "correct" in d:
        agg |= {"accuracy": ("correct", "mean"), "model_logodds": ("margin_first", "mean"),
                "measured_prior": ("cf_first", "mean")}
    t = d.groupby("seq").agg(**agg).reset_index()
    t["predicted_bias_v2"] = v2["bias_slope"] * t.predicted_prior_first + v2["bias_intercept"]
    return t


def mode_freeze(args) -> None:
    v1, problems = ro.frozen_spec_or_exit(dry_run=True)
    if any("observer_frozen.yaml" in q for q in problems):
        raise SystemExit("the D-037 freeze is not intact: " + "; ".join(problems))
    spec = v1["models"][MODEL]
    fit, _ = ro.load_runs([args.fit_behavior], None)
    if set(fit.m) != {4}:
        raise SystemExit("fit on the 70-order (m = 4) set")
    f = prepare(fit, spec)
    y = fit.correct.to_numpy(float)
    X, off = logistic_models(f, y, np.asarray(spec["params"]["bayesian"]), spec)[PRIMARY]
    w = ob.fit_logistic(X, y, off)
    per = (fit.assign(prior=f["prior_first"]).groupby("seq")
           .agg(prior=("prior", "mean"), bias=("margin_first", "mean")).reset_index())
    slope, intercept = np.polyfit(per.prior, per.bias, 1)
    v2 = {"w_Q": float(w[0]), "intercept": float(w[1]), "bias_slope": float(slope),
          "bias_intercept": float(intercept), "constant_bias": float(per.bias.mean()),
          "fit_behavior": args.fit_behavior, "fit_commit": io.git_state()["commit"]}

    new = ro.prompts_frame(args.new_prompts)
    if set(new.m) != {4}:
        raise SystemExit("the new prompt set must be m = 4")
    fn = prepare(new, spec)
    p_v1 = expit(ro.design("bayesian", fn) @ np.asarray(spec["params"]["bayesian"]))
    p_v2 = expit(v2_logit(fn, spec, v2))
    pred = per_order(new, fn, p_v1, p_v2, v2)
    dest = io.REPO_ROOT / "docs" / "predictions" / f"observer_v2_{Path(args.new_prompts).stem}.csv"
    pred.to_csv(dest, index=False)
    recs = io.read_jsonl(io.REPO_ROOT / args.new_prompts)
    out = {"frozen": True, "decision": "D-039", "base": "configs/observer_frozen.yaml",
           "model": MODEL, "observer_v2": v2,
           "new_prompt_predictions": {"prompt_set": args.new_prompts,
                                      "prompt_set_hash": io.prompt_set_hash(recs),
                                      "file": io.rel_path(dest)}}
    (io.REPO_ROOT / FROZEN_V2).write_text(
        "# D-039: observer v2 (written by run_exp1_observer_v2.py --mode freeze). Commit this\n"
        "# file and the predictions before the new set's behavior run.\n"
        + yaml.safe_dump(json_safe(out), sort_keys=False))
    print(json.dumps(v2, indent=1))
    print(pred.describe().T[["mean", "min", "max"]].round(3).to_string())
    print(f"wrote {FROZEN_V2} and {io.rel_path(dest)}; commit both before the run")


def committed_or_problems(path: str) -> list[str]:
    p = io.REPO_ROOT / path
    problems = []
    head = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=io.REPO_ROOT,
                          capture_output=True, text=True)
    if not p.exists() or head.returncode or head.stdout != p.read_text():
        problems.append(f"{path} is not committed as it stands")
    if io.git_state()["dirty"] is not False:
        problems.append("the tree is not clean")
    return problems


def paired_order_ci(a_pred, b_pred, obs, stat, n_boot: int, seed: int = 0) -> tuple:
    """Interval of stat(a_pred, obs) - stat(b_pred, obs), resampling orders (draws where the
    statistic is undefined, e.g. a correlation with a constant, are dropped)."""
    rng = np.random.default_rng(seed)
    d = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(n_boot):
            i = rng.integers(0, len(obs), len(obs))
            d.append(stat(a_pred[i], obs[i]) - stat(b_pred[i], obs[i]))
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mode_test(args) -> None:
    frozen = yaml.safe_load((io.REPO_ROOT / FROZEN_V2).read_text())
    problems = committed_or_problems(FROZEN_V2) + committed_or_problems(
        frozen["new_prompt_predictions"]["file"])
    problems = sorted(set(problems))
    ps = io.RunConfig.from_yaml(io.REPO_ROOT / args.behavior / "config.yaml").prompt_set
    if io.prompt_set_hash(io.read_jsonl(io.REPO_ROOT / ps)) != frozen["new_prompt_predictions"][
            "prompt_set_hash"]:
        problems.append("the behavior run's prompt set is not the one predicted")
    if problems and not args.dry_run:
        raise SystemExit("refusing: " + "; ".join(problems) + " (--dry-run: NOT FROZEN)")
    v2 = frozen["observer_v2"]
    spec = ro.frozen_spec_or_exit(dry_run=True)[0]["models"][MODEL]
    df, _ = ro.load_runs([args.behavior], None)
    f = prepare(df, spec)
    y = df.correct.to_numpy(float)
    p_v1 = expit(ro.design("bayesian", f) @ np.asarray(spec["params"]["bayesian"]))
    p_v2 = expit(v2_logit(f, spec, v2))
    t = per_order(df, f, p_v1, p_v2, v2)
    pred = pd.read_csv(io.REPO_ROOT / frozen["new_prompt_predictions"]["file"])
    check = t.merge(pred, on="seq", suffixes=("", "_frozen"))
    if len(check) != len(t) or not np.allclose(check.predicted_accuracy_v2,
                                               check.predicted_accuracy_v2_frozen):
        problems.append("recomputed predictions differ from the committed ones")
    obs, a1, a2 = t.accuracy.to_numpy(), t.predicted_accuracy_v1.to_numpy(), \
        t.predicted_accuracy_v2.to_numpy()
    bias_obs, bias_v2 = t.model_logodds.to_numpy(), t.predicted_bias_v2.to_numpy()
    const = np.full(len(t), v2["constant_bias"])
    rng = np.random.default_rng(1)

    def boot(stat, pred_):
        d = [stat(pred_[i], obs[i]) for i in (rng.integers(0, len(obs), len(obs))
                                              for _ in range(args.n_boot))]
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    def pearson(p, o):
        return float(np.corrcoef(p, o)[0, 1])

    def mae(p, o):
        return float(np.mean(np.abs(p - o)))

    ll1, ll2 = ob.loglik(y, p_v1), ob.loglik(y, p_v2)
    d = ll2 - ll1
    boots = np.array([d[i].mean() for i in category_resamples(df, args.n_boot)])
    c1 = {"r_v2": pearson(a2, obs), "r_v2_ci": boot(pearson, a2), "r_v1": pearson(a1, obs),
          "r_v2_minus_v1_ci": paired_order_ci(a2, a1, obs, pearson, args.n_boot)}
    c1["met"] = bool(c1["r_v2_ci"][0] > 0 and c1["r_v2_minus_v1_ci"][0] > 0)
    c2 = {"gain_nats": float(d.mean()), "ci": (float(np.percentile(boots, 2.5)),
                                               float(np.percentile(boots, 97.5)))}
    c2["met"] = bool(c2["ci"][0] > 0)
    c3 = {"mae_v2": mae(bias_v2, bias_obs), "mae_constant": mae(const, bias_obs),
          "diff_ci": paired_order_ci(bias_v2, const, bias_obs, mae, args.n_boot)}
    c3["met"] = bool(c3["diff_ci"][1] < 0)
    metrics = pd.DataFrame(
        [{"target": "accuracy", "predictor": k, **order_metrics(p, obs)}
         for k, p in (("observer v1 (frozen D-037)", a1), ("observer v2", a2))]
        + [{"target": "model log-odds (first label)", "predictor": k, **order_metrics(p, bias_obs)}
           for k, p in (("observer v2 bias map", bias_v2),
                        ("measured N/A prior (needs extra runs)", t.measured_prior.to_numpy()))])
    summary = {"exploratory": True, "decision": "D-039", "frozen": not problems,
               "problems": problems, "behavior": args.behavior, "observer_v2": v2,
               "criteria": {"C1": c1, "C2": c2, "C3": c3},
               "prompt_loglik": {"v1": float(ll1.mean()), "v2": float(ll2.mean())},
               "n_orders": len(t), "n_prompts": len(df), "n_boot": args.n_boot}
    cfg = io.RunConfig(exp="exp1observerv2", model=MODEL, prompt_set=args.behavior,
                       desc=args.desc or "observer-v2-test", extra=vars(args))
    with io.Run(cfg) as run:
        t.to_csv(run.path("orders.csv"), index=False)
        metrics.to_csv(run.path("metrics.csv"), index=False)
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        lines = [f"# Observer v2 on new prompts ({MODEL})", "",
                 ("**Frozen predictions (D-039), evaluated once.**" if not problems else
                  "**NOT FROZEN:** " + "; ".join(problems)), "",
                 "```", json.dumps(json_safe(summary["criteria"]), indent=1), "```", "",
                 metrics.round(3).to_markdown(index=False), "",
                 t.round(3).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:12]))
        print("run dir:", run.dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["freeze", "test"])
    ap.add_argument("--fit-behavior", default=None, help="freeze: the first 70-order run")
    ap.add_argument("--new-prompts", default=None, help="freeze: the new prompt set")
    ap.add_argument("--behavior", default=None, help="test: the new set's behavior run")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    if args.mode == "freeze":
        if not (args.fit_behavior and args.new_prompts):
            raise SystemExit("--fit-behavior and --new-prompts are required")
        mode_freeze(args)
    else:
        if not args.behavior:
            raise SystemExit("--behavior is required")
        mode_test(args)


if __name__ == "__main__":
    main()
