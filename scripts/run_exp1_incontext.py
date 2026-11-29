"""T-027: learners on the representations inside the prompt vs the LLM (EXPLORATORY).

    uv run python scripts/run_exp1_incontext.py --run results/<exp1 run with demo states> \
        [--neutral-prompt-level results/<T-025 run on the same prompts>] [--state-step 2] \
        [--state-from results/<incontext run on val>]

Needs an Exp 1 behavior run that cached `query_item` and `demo_items` (run config positions
[query_item, decision, demo_items], cache_activations: true). No model is run.

At each saved demo state: prototype, nearest-exemplar, GCM and recency-weighted learners on the
query's and the demos' states in the prompt (analysis/incontext.py). Then

1. each learner's accuracy, and how often it gives the LLM's answer, by m and pattern answer;
2. Spearman rho of each learner's margin with the LLM margin, within m;
3. out-of-fold R^2 of the LLM margin (T-026's design and folds) with the in-context margins
   as the geometry features; with --neutral-prompt-level, the same with T-025's neutral-rep
   margins on the same prompts, for comparison.

The reported state is the one where order + in-context margins predict the LLM margin best out
of fold, chosen on the same data (exploratory), unless `--state` or `--state-from` (an earlier
run of this script, on val) fixes it: then the state is chosen on other data (D-023 secondary).

Attention-sink check (review A3): in the arrow template the first demo item can sit at token 0,
Qwen's attention-sink position. With demo positions in the cache (`demo_index.pos`), the report
gives the learners' within-m rho at the reported state on prompts whose first demo is at token 0
and on the rest.

Outputs: layer_profile.csv, learners.csv, predictors_cv.csv, prompts.parquet, summary.json,
REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_incontext
from run_exp1_order import r2_gain_ci

from icl_geometry import io
from icl_geometry.analysis.exp1 import _merged
from icl_geometry.analysis.incontext import learner_margins
from icl_geometry.analysis.order import (
    add_order_columns,
    cv_predictions,
    design,
    prediction_scores,
)
from icl_geometry.analysis.prompt_level import MARGINS, spearman_within_groups
from icl_geometry.plotting import apply_style, depth, save

CHUNK = 2048


def incontext_margins(df: pd.DataFrame, q_acts, q_row: np.ndarray, d_states, demo_rows: dict,
                      label_of_row: np.ndarray, state: int, k: int) -> pd.DataFrame:
    """Learner margins for every prompt at query state `state` and demo state column `k`."""
    parts = []
    for _, g in df.groupby("m"):  # one demo count per block
        idx = g.index.to_numpy()
        for s in range(0, len(idx), CHUNK):
            ii = idx[s : s + CHUNK]
            rows = np.stack([demo_rows[c] for c in df.context.to_numpy()[ii]])  # [n, 2m]
            q = np.asarray(q_acts[q_row[ii], state], dtype=np.float32)
            D = np.asarray(d_states[rows.ravel(), k], dtype=np.float32).reshape(
                len(ii), rows.shape[1], -1)
            A = label_of_row[rows] == df.correct_label.to_numpy()[ii, None]
            parts.append(pd.DataFrame(learner_margins(q, D, A), index=ii))
    return pd.concat(parts).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Exp 1 behavior run with demo states")
    ap.add_argument("--neutral-prompt-level", default=None, help="T-025 run, same prompts")
    ap.add_argument("--state-step", type=int, default=2, help="every k-th saved demo state")
    fix = ap.add_mutually_exclusive_group()
    fix.add_argument("--state", type=int, default=None, help="report this state (from val)")
    fix.add_argument("--state-from", default=None, help="incontext run on val: report its "
                     "selected state")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--desc", default="incontext")
    args = ap.parse_args()

    src = io.REPO_ROOT / args.run
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    meta = json.loads((src / "metadata.json").read_text())
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    beh = pd.read_parquet(src / "behavior.parquet")
    df = add_order_columns(_merged(prompts[prompts.experiment == "exp1"], beh)
                           .reset_index(drop=True))
    cache = io.REPO_ROOT / meta["activation_cache"]
    q_acts, q_index = io.load_activations(cache, "query_item")
    d_states, d_index, contexts, kept = io.load_demo_states(cache)
    q_row = df.prompt_id.map(dict(zip(q_index.prompt_id, q_index.row, strict=True))).to_numpy()
    df["context"] = df.prompt_id.map(dict(zip(contexts.prompt_id, contexts.context,
                                              strict=True)))
    demo_rows = {c: g.sort_values("k").row.to_numpy() for c, g in d_index.groupby("context")}
    label_of_row = d_index.set_index("row").label.sort_index().to_numpy()
    n_states = q_acts.shape[1]
    states = kept[:: args.state_step]
    if kept[-1] not in states:
        states.append(kept[-1])
    fixed_state = args.state
    if args.state_from:
        io.require_val_source(args.state_from, cfg.model, "--state-from")
        prev = json.loads((io.REPO_ROOT / args.state_from / "summary.json").read_text())
        fixed_state = int(prev["selected_state"])
    if fixed_state is not None:
        if fixed_state not in kept:
            raise SystemExit(f"state {fixed_state} was not saved (demo states {kept})")
        states = [fixed_state]
    exploratory = fixed_state is None
    # first demo of the prompt's context at token 0 (attention sink), if positions were saved
    first_at_sink = None
    if "pos" in d_index:
        sink_ctx = set(d_index[(d_index.k == 0) & (d_index.pos == 0)].context)
        first_at_sink = df.context.isin(sink_ctx).to_numpy()

    neutral = None
    if args.neutral_prompt_level:
        neutral = pd.read_parquet(io.REPO_ROOT / args.neutral_prompt_level / "prompts.parquet",
                                  columns=["prompt_id", *MARGINS])
        neutral = df[["prompt_id"]].merge(neutral, on="prompt_id", how="left")
        if neutral[list(MARGINS)].isna().any().any():
            raise SystemExit("the neutral prompt-level run does not cover these prompts")

    out_cfg = io.RunConfig(exp="exp1incontext", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc=args.desc, extra=vars(args) | {"demo_states": kept})
    with io.Run(out_cfg) as run:
        y, correct = df.margin.to_numpy(), df.correct.to_numpy().astype(bool)
        base_sets = design(df, [])
        fixed = cv_predictions(df, "margin", {k: base_sets[k] for k in ("base", "order")},
                               n_folds=args.n_folds)
        prof, by_state = [], {}
        learners = None
        for s in states:
            mg = incontext_margins(df, q_acts, q_row, d_states, demo_rows, label_of_row, s,
                                   kept.index(s))
            learners = list(mg.columns)
            d = df.join(mg)
            sets = design(d, learners)
            pred = cv_predictions(d, "margin", {k: sets[k] for k in ("geometry",
                                                                       "order + geometry")},
                                  n_folds=args.n_folds)
            row = {"state": s, "depth": float(depth(s, n_states)),
                   "r2_geometry": prediction_scores(y, correct, pred["geometry"].to_numpy())["r2"],
                   "r2_order_geometry": prediction_scores(
                       y, correct, pred["order + geometry"].to_numpy())["r2"]}
            for c in learners:
                row[f"rho_within_m_{c}"] = spearman_within_groups(d, c, "margin", "m")
                row[f"accuracy_{c}"] = float((d[c] > 0).mean())
            prof.append(row)
            by_state[s] = (mg, pred)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
                  flush=True)
        prof = pd.DataFrame(prof)
        r2_base = prediction_scores(y, correct, fixed["base"].to_numpy())["r2"]
        r2_order = prediction_scores(y, correct, fixed["order"].to_numpy())["r2"]
        prof["r2_order"] = r2_order
        best = (fixed_state if fixed_state is not None
                else int(prof.loc[prof.r2_order_geometry.idxmax(), "state"]))
        mg, pred = by_state[best]
        d = df.join(mg)
        sink = None
        if first_at_sink is not None:
            sink = {"share_first_demo_at_token0": float(first_at_sink.mean())}
            for name, mask in (("first_demo_at_token0", first_at_sink),
                               ("first_demo_after_token0", ~first_at_sink)):
                g = d[mask]
                sink[name] = {c: (spearman_within_groups(g, c, "margin", "m") if len(g) > 2
                                  else float("nan")) for c in learners}

        # learners' accuracy and agreement with the LLM, by m and pattern answer
        rows = []
        for (m, pa), g in d.groupby(["m", "pattern_answer"]):
            for c in learners:
                right = g[c].to_numpy() > 0
                rows.append({"m": m, "pattern_answer": pa, "learner": c, "n": len(g),
                             "learner_accuracy": float(right.mean()),
                             "llm_accuracy": float(g.correct.mean()),
                             "same_answer_as_llm": float((right == g.correct.to_numpy()).mean())})
        learn = pd.DataFrame(rows)
        learn.to_csv(run.path("learners.csv"), index=False)

        # prediction of the LLM margin at the reported state, with CIs on the gains
        preds = {"base": fixed["base"], "order": fixed["order"],
                 "in-context geometry": pred["geometry"],
                 "order + in-context geometry": pred["order + geometry"]}
        gains = {"in-context geometry over order": ("order + in-context geometry", "order")}
        if neutral is not None:
            dn = df.join(neutral[list(MARGINS)])
            sets_n = design(dn, list(MARGINS))
            pn = cv_predictions(dn, "margin", {k: sets_n[k] for k in ("geometry",
                                                                        "order + geometry")},
                                n_folds=args.n_folds)
            preds["neutral geometry"] = pn["geometry"]
            preds["order + neutral geometry"] = pn["order + geometry"]
            gains["in-context over neutral geometry (with order)"] = (
                "order + in-context geometry", "order + neutral geometry")
        cv = pd.DataFrame([{"features": k, **prediction_scores(y, correct, p.to_numpy())}
                           for k, p in preds.items()])
        cv.to_csv(run.path("predictors_cv.csv"), index=False)
        gain_ci = {}
        for name, (full, base) in gains.items():
            lo, hi = r2_gain_ci(y, preds[full].to_numpy(), preds[base].to_numpy(), df,
                                args.n_boot)
            gain_ci[name] = {"gain": float(cv.set_index("features").r2[full]
                                           - cv.set_index("features").r2[base]),
                             "ci95": [lo, hi]}
        prof.to_csv(run.path("layer_profile.csv"), index=False)
        io.write_parquet(d[["prompt_id", "a", "b", "m", "pattern_answer", "margin", "correct",
                            *learners]], run.path("prompts.parquet"))

        summary = {"exploratory": exploratory, "selected_state": best,
                   "state_source": ("selected on these data" if exploratory else
                                    args.state_from or "--state"),
                   "attention_sink": sink, "n_states": int(n_states),
                   "demo_states": kept, "n_prompts": len(df), "r2_base": r2_base,
                   "r2_order": r2_order, "learners": learners,
                   "r2": cv.set_index("features").r2.to_dict(), "r2_gains": gain_ci}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_incontext({"incontext": run.dir}), run.path("exp1_incontext.png"))

        lines = [
            f"# Experiment 1: learners on in-context states ({cfg.model})", "",
            ("**EXPLORATORY (T-027): the state is chosen on the same data.**" if exploratory
             else f"State fixed in advance ({summary['state_source']}); secondary analysis."),
            "",
            f"Behavior and states: `{args.run}`; {len(df)} prompts; demo states saved: "
            f"{kept}. Reported state: {best}" + (
                " (best out-of-fold R^2 of order + in-context margins for the LLM margin)."
                if exploratory else "."), "",
            "## Predicting the LLM margin (out of fold, folds = category pairs)", "",
            cv.round(3).to_markdown(index=False), "",
            "R^2 gains (category-bootstrap 95% CI): " + "; ".join(
                f"{k}: {v['gain']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                for k, v in gain_ci.items()) + ".", "",
            *([] if sink is None else [
                "## First demo at token 0 (attention sink)", "",
                f"{sink['share_first_demo_at_token0']:.1%} of prompts have their first demo "
                "item at token 0. Within-m rho with the LLM margin, at the reported state:", "",
                pd.DataFrame({k: sink[k] for k in ("first_demo_at_token0",
                                                    "first_demo_after_token0")})
                .round(3).to_markdown(), ""]),
            "## Learners vs the LLM, by m and pattern answer", "",
            learn.round(3).to_markdown(index=False), "",
            "## By state", "", prof.round(3).to_markdown(index=False), "",
            "![in context](exp1_incontext.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:12]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
