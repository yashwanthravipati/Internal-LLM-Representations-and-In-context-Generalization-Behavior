"""D-039 part B: can the observer choose better demo orders? (EXPLORATORY; no model is run.)

    uv run python scripts/run_exp1_order_choice.py --behavior results/<70-order behavior run> \
        --observer v1|v2

On a 70-order prompt set every base prompt (demo items, query, label map) appears in all 70
orders, so the model's accuracy under any order-choosing rule can be read off without new runs.
The observer predicts each order's lean toward the label set's first word from the label
sequence alone (v1: the frozen D-037 DBM prior; v2: its frozen bias map, D-039 part A) and never
sees the correct answer:

* **neutral orders** (primary): the K = 10 orders with the smallest predicted |lean|, against
  all 70 orders (the average order) and the K orders with the largest predicted |lean|;
* **evidence-aligned order** (secondary): per base prompt, the observer's own guess from the
  geometry (the sign of the log-likelihood ratio between the two demo classes, computed without
  the answer), then the order whose predicted lean most favours the guessed label. This uses the
  order effect as a lever; the guess's own accuracy is reported next to it.

Accuracies and paired differences with category-bootstrap 95% intervals. v2 was fitted on the
first 70-order set, so `--observer v2` refuses that set (circular).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import run_exp1_observer as ro
import yaml
from make_figures import order_choice
from run_exp1_lens_observer import json_safe
from run_exp1_observer_v2 import FROZEN_V2, MODEL, prepare

from icl_geometry import io
from icl_geometry.analysis.exp1 import category_resamples
from icl_geometry.plotting import apply_style, save

K = 10


def predicted_lean(prior_first: pd.Series, observer: str, v2: dict | None) -> pd.Series:
    """Predicted lean toward the first label word per order (log-odds scale of the observer)."""
    if observer == "v1":
        return prior_first
    return v2["bias_slope"] * prior_first + v2["bias_intercept"]


def strategies(df: pd.DataFrame, lean: pd.Series, k: int = K) -> dict[str, np.ndarray]:
    """name -> boolean row mask of the prompts each rule would use."""
    rank = lean.abs().sort_values(kind="stable")
    neutral, flagged = set(rank.index[:k]), set(rank.index[-k:])
    best_f, best_s = lean.idxmax(), lean.idxmin()
    guess_first = (df.sign * df.llr).to_numpy() > 0  # the LLR toward the first word's class
    aligned = np.where(guess_first, df.seq == best_f, df.seq == best_s)
    return {"all 70 orders": np.ones(len(df), bool),
            f"{k} most neutral orders": df.seq.isin(neutral).to_numpy(),
            f"{k} most biased orders": df.seq.isin(flagged).to_numpy(),
            "single most neutral order": (df.seq == rank.index[0]).to_numpy(),
            "evidence-aligned order": np.asarray(aligned, bool)}


def weighted_means(correct: np.ndarray, masks: dict, w: np.ndarray) -> dict[str, float]:
    return {k: float((w * correct * m).sum() / (w * m).sum()) for k, m in masks.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", required=True)
    ap.add_argument("--observer", choices=["v1", "v2"], default="v1")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    v1 = ro.frozen_spec_or_exit(dry_run=True)[0]
    spec = v1["models"][MODEL]
    v2 = None
    if args.observer == "v2":
        v2 = yaml.safe_load((io.REPO_ROOT / FROZEN_V2).read_text())["observer_v2"]
        if v2["fit_behavior"] == args.behavior:
            raise SystemExit("observer v2 was fitted on this run (circular)")
    df, _ = ro.load_runs([args.behavior], None)
    if df.groupby(["query_item", "label_map", "demo_set", "a", "b"]).seq.nunique().min() != 70:
        raise SystemExit("expects a 70-order set (every base prompt in all 70 orders)")
    f = prepare(df, spec)
    df["prior_first"] = f["prior_first"]
    per = df.groupby("seq").agg(prior_first=("prior_first", "mean"),
                                accuracy=("correct", "mean"),
                                model_logodds=("margin_first", "mean")).reset_index()
    per["predicted_lean"] = predicted_lean(per.prior_first, args.observer, v2).to_numpy()
    lean = per.set_index("seq").predicted_lean
    masks = strategies(df, lean)
    correct = df.correct.to_numpy(float)
    est = weighted_means(correct, masks, np.ones(len(df)))
    guess_acc = float((df.llr.to_numpy() > 0).mean())  # llr is signed toward the true class
    boots = []
    for idx in category_resamples(df, args.n_boot):
        w = np.bincount(idx, minlength=len(df)).astype(float)
        boots.append(weighted_means(correct, masks, w))
    B = pd.DataFrame(boots)
    rows = [{"rule": k, "accuracy": v, "ci_low": float(B[k].quantile(0.025)),
             "ci_high": float(B[k].quantile(0.975)), "n_prompts": int(masks[k].sum())}
            for k, v in est.items()]
    base = "all 70 orders"
    diffs = [{"rule": k, "minus": base, "difference": est[k] - est[base],
              "ci_low": float((B[k] - B[base]).quantile(0.025)),
              "ci_high": float((B[k] - B[base]).quantile(0.975))}
             for k in est if k != base]
    rank = lean.abs().sort_values(kind="stable")
    per["choice"] = np.where(per.seq.isin(rank.index[:K]), "neutral",
                             np.where(per.seq.isin(rank.index[-K:]), "biased", ""))
    summary = {"exploratory": True, "decision": "D-039", "observer": args.observer,
               "behavior": args.behavior, "k": K, "accuracies": rows,
               "differences_vs_all_orders": diffs,
               "observer_guess_accuracy": guess_acc,
               "neutral_orders": list(rank.index[:K]), "biased_orders": list(rank.index[-K:]),
               "evidence_aligned_orders": {"guess first word": lean.idxmax(),
                                           "guess second word": lean.idxmin()},
               "n_boot": args.n_boot, "git": io.git_state()}
    cfg = io.RunConfig(exp="exp1orderchoice", model=MODEL, prompt_set=args.behavior,
                       desc=args.desc or f"order-choice-{args.observer}", extra=vars(args))
    with io.Run(cfg) as run:
        per.to_csv(run.path("orders.csv"), index=False)
        pd.DataFrame(rows).to_csv(run.path("strategies.csv"), index=False)
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        apply_style()
        save(order_choice({"orderchoice": run.dir}), run.path("order_choice.png"))
        lines = [f"# Observer-chosen demo orders ({args.observer}, {MODEL})", "",
                 "**EXPLORATORY (D-039 part B).** The observer predicts each order's lean from "
                 "the label sequence alone and never sees the answer. 95% category-bootstrap "
                 f"intervals ({args.n_boot} draws).", "",
                 pd.DataFrame(rows).round(4).to_markdown(index=False), "",
                 pd.DataFrame(diffs).round(4).to_markdown(index=False), "",
                 f"The observer's own guess (geometry alone) is right on {guess_acc:.3f}.", "",
                 f"Neutral orders: {summary['neutral_orders']}", "",
                 f"Most biased orders: {summary['biased_orders']}", "",
                 "![order choice](order_choice.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:10]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
