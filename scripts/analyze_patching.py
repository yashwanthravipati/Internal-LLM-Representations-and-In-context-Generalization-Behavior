"""T-044: what the patching runs show, with intervals (EXPLORATORY; val runs).

    uv run python scripts/analyze_patching.py \
        --exp1 results/<exp1-order patching run> --exp2 results/<exp2 patching run>

No model is run: reads each run's patched.parquet and its prompt set.

Exp 1 (where does the demo order take over?). Targets: m = 2 prompts whose labels alternate
so that the answer breaks the pattern; sources: the same demos in a non-alternating order that
ends on the correct label. One state is patched at a time, at the answer position (decision)
or at the query item. Per position and state: the accuracy change and the share of the
target-to-source accuracy difference restored (recovery), with 95% CIs from a bootstrap over
query items; and how often the answer follows the source, against the unpatched rate.
Summaries: the first decision state whose change is reliably above 0, the first with recovery
of at least one half, the largest recovery before the late states, and the largest query-item
recovery. Late decision states (from --late-from, default 20) are close to the output, so
recovery there is expected by construction (PLAN §5): the question is where it starts.
Recovery is also split by the source's label pattern (blocked or other).

Exp 2 (Mante vs Flesch). CIs resample demo contexts (targets sharing the same demos, D-030), not
query items: the patching effect at the answer position depends on the demos. Per condition
(item <- shuffled / other cue over the query window, decision <- shuffled / other cue over the
decision window): the paired accuracy change from the
unpatched target, and the change in how often the answer follows the source (unpatched: the
target's own answer already matches the source's on some prompts). Contrasts: other cue minus
shuffled at each position (paired by target). Split by m. Caveat (D-028): the other-cue and
shuffled sources differ from the target in their demo-label sequence; items and demo order
match.

Outputs: exp1_states.csv, exp1_by_source_pattern.csv, exp2_conditions.csv, exp2_by_m.csv,
summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import patching_summary

from icl_geometry import io
from icl_geometry.analysis.causal import (
    demo_contexts,
    group_bootstrap,
    paired_change_ci,
    recovery,
    recovery_ci,
)
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.plotting import apply_style, save


def load(run: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, io.RunConfig]:
    d = io.REPO_ROOT / run
    cfg = io.RunConfig.from_yaml(d / "config.yaml")
    res = pd.read_parquet(d / "patched.parquet")
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    meta = json.loads((d / "summary.json").read_text())
    return res, prompts, meta, cfg


def baseline_follows(g: pd.DataFrame) -> np.ndarray:
    """The unpatched target already gives the source's answer: both right or both wrong on the
    target's labels (source_correct is scored on them, review C1)."""
    return (g.baseline_correct == g.source_correct).to_numpy(float)


def state_row(g: pd.DataFrame, n_boot: int, group: str = "query_item") -> dict:
    acc, acc_t, acc_s = g.correct.mean(), g.baseline_correct.mean(), g.source_correct.mean()
    items = g[group].to_numpy()
    lo, hi = paired_change_ci(g.correct, g.baseline_correct, items, n_boot)
    rlo, rhi = recovery_ci(g, n_boot, group=group)
    bf = baseline_follows(g)
    flo, fhi = paired_change_ci(g.follows_source, bf, items, n_boot)
    return {"n": len(g), "n_items": int(g.query_item.nunique()), "accuracy": acc,
            "target_accuracy": acc_t, "source_accuracy": acc_s,
            "change": acc - acc_t, "change_ci_low": lo, "change_ci_high": hi,
            "recovery": recovery(acc, acc_t, acc_s), "recovery_ci_low": rlo,
            "recovery_ci_high": rhi, "follows_source": g.follows_source.mean(),
            "follows_unpatched": bf.mean(), "follows_shift": g.follows_source.mean() - bf.mean(),
            "follows_shift_ci_low": flo, "follows_shift_ci_high": fhi}


def exp1_analysis(res: pd.DataFrame, prompts: pd.DataFrame, n_boot: int,
                  late_from: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    windows = res[res.state_first != res.state_last]  # --exp1-windows conditions
    res = res[res.state_first == res.state_last]
    rows = []
    for (pos, s), g in res.groupby(["position", "state_first"]):
        rows.append({"position": pos, "state": int(s), **state_row(g, n_boot)})
    st = pd.DataFrame(rows).sort_values(["position", "state"]).reset_index(drop=True)
    win = pd.DataFrame([{"condition": c, "position": g.position.iloc[0],
                         "states": f"{g.state_first.iloc[0]}-{g.state_last.iloc[0]}",
                         **state_row(g, n_boot)} for c, g in windows.groupby("condition")])

    p = add_order_columns(prompts)
    src_pattern = p.set_index("prompt_id").pattern
    res = res.assign(source_pattern=res.source_id.map(src_pattern))
    by_src = []
    for (pos, s, sp), g in res.groupby(["position", "state_first", "source_pattern"]):
        acc, acc_t, acc_s = g.correct.mean(), g.baseline_correct.mean(), g.source_correct.mean()
        by_src.append({"position": pos, "state": int(s), "source_pattern": sp, "n": len(g),
                       "accuracy": acc, "target_accuracy": acc_t, "source_accuracy": acc_s,
                       "recovery": recovery(acc, acc_t, acc_s)})
    by_src = pd.DataFrame(by_src)

    dec = st[st.position == "decision"].set_index("state")
    qi = st[st.position == "query_item"].set_index("state")
    reliable = dec.index[dec.change_ci_low > 0]
    half = dec.index[dec.recovery >= 0.5]
    mid = dec[dec.index < late_from]
    peak = int(mid.recovery.idxmax())
    qpeak = int(qi.recovery.abs().idxmax())
    summary = {
        "n_targets": int(res.target_id.nunique()), "n_items": int(res.query_item.nunique()),
        "target_accuracy": float(dec.target_accuracy.iloc[0]),
        "source_accuracy": float(dec.source_accuracy.iloc[0]),
        "late_from": late_from,
        "decision_first_reliable_state": int(reliable.min()) if len(reliable) else None,
        "decision_first_half_recovery_state": int(half.min()) if len(half) else None,
        "decision_peak_before_late": {"state": peak, **dec.loc[peak, [
            "recovery", "recovery_ci_low", "recovery_ci_high", "accuracy"]].to_dict()},
        "query_item_largest_abs_recovery": {"state": qpeak, **qi.loc[qpeak, [
            "recovery", "recovery_ci_low", "recovery_ci_high", "change", "change_ci_low",
            "change_ci_high"]].to_dict()},
        "query_item_states_with_reliable_change": [int(s) for s in qi.index[
            (qi.change_ci_low > 0) | (qi.change_ci_high < 0)]],
        "source_patterns": res.drop_duplicates("target_id").source_pattern.value_counts()
        .to_dict(),
        "windows": win.to_dict("records"),
    }
    return st, by_src, summary


def exp2_analysis(res: pd.DataFrame, prompts: pd.DataFrame,
                  n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    res = res.assign(m=res.target_id.map(prompts.set_index("prompt_id").m),
                     context=res.target_id.map(demo_contexts(prompts)))
    if res.context.isna().any():
        raise SystemExit("patched targets missing from the prompt set")
    order = ["item <- shuffled", "item <- other cue", "decision <- shuffled",
             "decision <- other cue"]
    rows = [{"condition": c, "position": g.position.iloc[0],
             "states": f"{g.state_first.iloc[0]}-{g.state_last.iloc[0]}",
             **state_row(g, n_boot, "context")}
            for c in order for g in [res[res.condition == c]] if len(g)]
    cond = pd.DataFrame(rows)
    by_m = pd.DataFrame([{"condition": c, "m": int(m), "n": len(g),
                          "change": g.correct.mean() - g.baseline_correct.mean(),
                          "follows_shift": g.follows_source.mean() - baseline_follows(g).mean()}
                         for c in order for m, g in res[res.condition == c].groupby("m")])
    contrasts = {}
    for pos in ("item", "decision"):
        a = res[res.condition == f"{pos} <- other cue"].set_index("target_id")
        b = res[res.condition == f"{pos} <- shuffled"].set_index("target_id")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        d = a.correct.to_numpy(float) - b.correct.to_numpy(float)
        draws = group_bootstrap({"d": d}, a.context.to_numpy(), lambda m: m["d"], n_boot)
        contrasts[f"{pos}: other cue - shuffled (accuracy)"] = {
            "estimate": float(d.mean()), "ci95": [float(np.percentile(draws, 2.5)),
                                                  float(np.percentile(draws, 97.5))],
            "n_targets": len(common)}
    summary = {"n_targets": int(res.target_id.nunique()), "n_items": int(res.query_item.nunique()),
               "n_contexts": int(res.context.nunique()),
               "target_accuracy": float(res.drop_duplicates("target_id").baseline_correct.mean()),
               "contrasts": contrasts}
    return cond, by_m, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True, help="exp1-order patching run")
    ap.add_argument("--exp2", required=True, help="exp2 patching run")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--late-from", type=int, default=20,
                    help="decision states from here on are treated as near-output")
    ap.add_argument("--desc", default="patching-analysis")
    args = ap.parse_args()

    r1, p1, m1, c1 = load(args.exp1)
    r2, p2, m2, c2 = load(args.exp2)
    if m1["design"] != "exp1-order" or m2["design"] != "exp2":
        raise SystemExit("--exp1 must be an exp1-order run and --exp2 an exp2 run")
    if c1.model != c2.model:
        raise SystemExit(f"different models: {c1.model} vs {c2.model}")
    splits = sorted(set(p1.split) | set(p2.split))

    cfg = io.RunConfig(exp="patchinganalysis", model=c1.model,
                       prompt_set=f"{c1.prompt_set},{c2.prompt_set}", desc=args.desc,
                       extra=vars(args) | {"splits": splits})
    with io.Run(cfg) as run:
        st, by_src, s1 = exp1_analysis(r1, p1, args.n_boot, args.late_from)
        cond, by_m, s2 = exp2_analysis(r2, p2, args.n_boot)
        st.to_csv(run.path("exp1_states.csv"), index=False)
        by_src.to_csv(run.path("exp1_by_source_pattern.csv"), index=False)
        cond.to_csv(run.path("exp2_conditions.csv"), index=False)
        by_m.to_csv(run.path("exp2_by_m.csv"), index=False)
        summary = {"exploratory": True, "splits": splits, "model": c1.model,
                   "n_layers": int(m1["n_layers"]), "exp1": s1, "exp2": s2,
                   "sources": {"exp1": args.exp1, "exp2": args.exp2}}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(patching_summary({"patchanalysis": run.dir}), run.path("patching_summary.png"))

        def md(t, cols=None, nd=3):
            return (t[cols] if cols else t).round(nd).to_markdown(index=False)

        pk, qp = s1["decision_peak_before_late"], s1["query_item_largest_abs_recovery"]
        cols1 = ["position", "state", "n", "accuracy", "change", "change_ci_low",
                 "change_ci_high", "recovery", "recovery_ci_low", "recovery_ci_high",
                 "follows_source", "follows_unpatched"]
        lines = [
            f"# Patching: where the order takes over and where the rule is applied ({c1.model})",
            "",
            f"**EXPLORATORY (T-044), {' + '.join(splits)} split.** Runs: `{args.exp1}`, "
            f"`{args.exp2}`. 95% CIs: bootstrap over query items (Exp 1) and demo contexts "
            f"(Exp 2) ({args.n_boot} draws).", "",
            "## Exp 1: demo order", "",
            f"{s1['n_targets']} targets ({s1['n_items']} query items), m = 2, answer breaks an "
            f"alternating label sequence. Unpatched accuracy {s1['target_accuracy']:.3f}; the "
            f"same demos in the source order: {s1['source_accuracy']:.3f}. Source patterns: "
            f"{s1['source_patterns']}.", "",
            f"- First decision state whose accuracy change is reliably above 0: "
            f"{s1['decision_first_reliable_state']}; first with recovery >= 0.5: "
            f"{s1['decision_first_half_recovery_state']}.",
            f"- Largest recovery before state {args.late_from}: state {pk['state']}, "
            f"{pk['recovery']:.3f} [{pk['recovery_ci_low']:.3f}, {pk['recovery_ci_high']:.3f}] "
            f"(accuracy {pk['accuracy']:.3f}).",
            f"- Query item: largest |recovery| at state {qp['state']}, {qp['recovery']:.3f} "
            f"[{qp['recovery_ci_low']:.3f}, {qp['recovery_ci_high']:.3f}]; accuracy change "
            f"{qp['change']:+.3f} [{qp['change_ci_low']:+.3f}, {qp['change_ci_high']:+.3f}]. "
            f"States with a change whose CI excludes 0: "
            f"{s1['query_item_states_with_reliable_change'] or 'none'}.", "",
            f"States from {args.late_from} on are near the output, where recovery is expected "
            "by construction.", "",
            md(st, cols1), "",
            *(["Windows of states patched at once:", "",
               md(pd.DataFrame(s1["windows"]), ["condition", "states", "n", "accuracy",
                                                "change", "change_ci_low", "change_ci_high",
                                                "recovery", "recovery_ci_low",
                                                "recovery_ci_high"]), ""]
              if s1["windows"] else []),
            "Recovery by the source's label pattern:", "",
            md(by_src.pivot_table(index=["position", "state"], columns="source_pattern",
                                  values="recovery").reset_index()), "",
            "## Exp 2: regrouping (Mante vs Flesch)", "",
            f"{s2['n_targets']} incongruent targets ({s2['n_items']} query items, "
            f"{s2['n_contexts']} demo contexts); unpatched "
            f"accuracy {s2['target_accuracy']:.3f}. Change = patched minus unpatched accuracy "
            "(paired); follows shift = how much more often the answer follows the source than "
            "the unpatched target already did.", "",
            md(cond[["condition", "states", "n", "accuracy", "change", "change_ci_low",
                     "change_ci_high", "follows_source", "follows_unpatched", "follows_shift",
                     "follows_shift_ci_low", "follows_shift_ci_high"]]), "",
            "Contrasts (paired by target): " + "; ".join(
                f"{k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                for k, v in s2["contrasts"].items()) + ".", "",
            "By m:", "", md(by_m), "",
            "Caveat (D-028): the other-cue and shuffled sources differ from the target in their "
            "demo-label sequence; the items and demo order match.", "",
            "![patching](patching_summary.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:22]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
