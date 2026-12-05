"""Causal tests by activation patching (T-044, D-026; EXPLORATORY on val).

    uv run python scripts/run_patching.py --design exp2 --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp2_fixedctx_val.jsonl
    uv run python scripts/run_patching.py --design exp1-order --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp1_orderpairs_val.jsonl

Needs the model: run it on Modal (`make remote`). See analysis/causal.py for the pairs.

* exp2: for each incongruent main-condition target, the query item's states over the D-021
  query window (states 5-14) or the answer position's states over the decision window (states
  15-19) are replaced by the same item's / position's states from the shuffled-label twin or from
  the same demos relabelled by the other attribute (the swapped_cue twin). Reported per
  condition: accuracy, its change from the unpatched target, and how often the target now gives
  the source's answer.

Every margin, the source's included, is scored on the *target's* labels (review C1): for an
other-cue source, the source's own correct label is the target's incorrect one, so
`source_accuracy` = how often the unpatched source gives the target's correct answer, and
`recovery` = the share of the target-to-source difference in that accuracy the patch restores.
* exp1-order: targets whose answer breaks an alternating label sequence get the decision or
  query-item state from the same demos in a non-alternating order, one state at a time, and
  (with --exp1-windows) over a window of states at once.
  Reported per position and state: accuracy and the share of the target-to-source accuracy
  difference the patch restores.

Outputs: patched.parquet, summary.csv, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import patching

from icl_geometry import io
from icl_geometry.analysis.causal import (
    EXP2_KINDS,
    bootstrap_mean,
    exp1_order_pairs,
    exp2_pairs,
    recovery,
)
from icl_geometry.behavior.scoring import encode_record, label_token_id
from icl_geometry.models.loading import load_model
from icl_geometry.models.patching import Patch, capture_states, patched_label_logps
from icl_geometry.plotting import apply_style, save


def parse_window(spec: str) -> list[int]:
    lo, hi = (int(v) for v in spec.split("-"))
    return list(range(lo, hi + 1))


FROZEN = "configs/patching_confirmatory.yaml"


def require_frozen(design: str, phash: str) -> None:
    """A full run on the test split is the D-030 test: refuse it unless the frozen file says
    `frozen: true`, names this prompt set's hash for the design and the tree is clean and
    committed (on Modal: the deployed image's state). Checked before the model is loaded, so a
    premature launch costs nothing and does not look at the test split."""
    import yaml

    spec = yaml.safe_load((io.REPO_ROOT / FROZEN).read_text())
    part = spec.get("exp1" if design == "exp1-order" else "exp2", {})
    problems = []
    if not spec.get("frozen"):
        problems.append(f"{FROZEN} is not frozen")
    if part.get("prompt_set_hash") != phash:
        problems.append(f"prompt set hash {phash}, frozen {part.get('prompt_set_hash')}")
    git = io.git_state()
    if git["dirty"] is not False or not git["commit"]:
        problems.append(f"the tree is not clean and committed ({git})")
    if problems:
        raise SystemExit("refusing a full test-split patching run (D-030): " + "; ".join(problems)
                         + ". Use --limit for a smoke test.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=["exp2", "exp1-order"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-set", required=True)
    ap.add_argument("--query-window", default="5-14", help="exp2, D-021")
    ap.add_argument("--decision-window", default="15-19", help="exp2, D-021")
    ap.add_argument("--state-step", type=int, default=1, help="exp1-order sweep")
    ap.add_argument("--exp1-windows", default=None,
                    help="exp1-order: extra conditions patching a window of states at once, "
                         "e.g. 'query_item:5-14,decision:15-19' (D-030, proposed)")
    ap.add_argument("--limit", type=int, default=None, help="random subset of targets")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    records = io.read_jsonl(io.REPO_ROOT / args.prompt_set)
    prompts = pd.DataFrame(records)
    phash = io.prompt_set_hash(records)
    splits = sorted(set(prompts.split))
    if splits == ["test"] and args.limit is None:
        require_frozen(args.design, phash)
    pairs = exp2_pairs(prompts) if args.design == "exp2" else exp1_order_pairs(prompts)
    if args.limit:
        keep = pd.Series(pairs.target_id.unique()).sample(
            min(args.limit, pairs.target_id.nunique()), random_state=0)
        pairs = pairs[pairs.target_id.isin(keep)].reset_index(drop=True)
    byid = prompts.set_index("prompt_id")

    cfg = io.RunConfig(exp="patching", model=args.model, prompt_set=args.prompt_set,
                       desc=args.design, extra=vars(args) | {
                           "n_pairs": len(pairs),
                           "prompt_set_hash": phash, "splits": splits})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        L = lm.n_layers
        ids = sorted(set(pairs.target_id) | set(pairs.source_id))
        enc = {i: encode_record(lm.tokenizer, byid.loc[i, "text"], byid.loc[i, "query_span"])
               for i in ids}
        tok = {i: {"query_item": enc[i][1], "decision": len(enc[i][0]) - 1} for i in ids}
        srcs = sorted(set(pairs.source_id))
        src_states = {pos: dict(zip(srcs, capture_states(
            lm, [enc[i][0] for i in srcs], [tok[i][pos] for i in srcs], args.batch_size),
            strict=True)) for pos in ("query_item", "decision")}

        def labels(i):
            r = byid.loc[i]
            return (label_token_id(lm.tokenizer, r.correct_label),
                    label_token_id(lm.tokenizer, r.incorrect_label))

        def margins(target_ids, patch_lists):
            lp = patched_label_logps(lm, [enc[i][0] for i in target_ids],
                                     [labels(i) for i in target_ids], patch_lists,
                                     args.batch_size)
            return lp[:, 0] - lp[:, 1]

        targets = sorted(set(pairs.target_id))
        base = dict(zip(targets, margins(targets, [[] for _ in targets]), strict=True))
        src_base = dict(zip(srcs, margins(srcs, [[] for _ in srcs]), strict=True))

        def src_margin(t, si):
            """The unpatched source's margin on the target's labels (review C1)."""
            if labels(t) == labels(si):
                return src_base[si]
            if labels(t) == labels(si)[::-1]:
                return -src_base[si]
            raise ValueError(f"{t} and {si} use different label words")

        if args.design == "exp2":
            other = "other_cue" if "other_cue" in set(pairs.source) else "other_cue_main"
            conditions = [(name, pos, other if src == "other_cue" else src,
                           parse_window(args.query_window if pos == "query_item"
                                        else args.decision_window))
                          for name, (pos, src) in EXP2_KINDS.items()]
        else:
            sweep = list(range(1, L + 1, args.state_step))
            conditions = [(f"{pos} state {s}", pos, "other_order", [s])
                          for pos in ("decision", "query_item") for s in sweep]
            for spec in filter(None, (args.exp1_windows or "").split(",")):
                pos, win = spec.split(":")
                if pos not in ("decision", "query_item"):
                    raise SystemExit(f"unknown position {pos!r} in --exp1-windows")
                conditions.append((f"{pos} window {win}", pos, "other_order", parse_window(win)))
        rows = []
        for name, pos, src, states in conditions:
            sub = pairs[pairs.source == src]
            if sub.empty:
                continue
            patch_lists = [[Patch(tok[t][pos], s, src_states[pos][si][s]) for s in states]
                           for t, si in zip(sub.target_id, sub.source_id, strict=True)]
            mg = margins(list(sub.target_id), patch_lists)
            for (t, si), m_ in zip(zip(sub.target_id, sub.source_id, strict=True), mg,
                                   strict=True):
                tr, sr = byid.loc[t], byid.loc[si]
                answer = tr.correct_label if m_ > 0 else tr.incorrect_label
                rows.append({"condition": name, "position": pos, "source": src,
                             "state_first": states[0], "state_last": states[-1],
                             "target_id": t, "source_id": si, "query_item": tr.query_item,
                             "margin": m_, "correct": m_ > 0,
                             "baseline_correct": base[t] > 0,
                             "source_correct": src_margin(t, si) > 0,  # on the target's labels
                             "source_own_correct": src_base[si] > 0,
                             "follows_source": answer == (sr.correct_label if src_base[si] > 0
                                                          else sr.incorrect_label)})
            print(name, round(float(np.mean(mg > 0)), 3), flush=True)
        res = pd.DataFrame(rows)
        io.write_parquet(res, run.path("patched.parquet"))

        summ = []
        for (name, pos, s0, s1), g in res.groupby(["condition", "position", "state_first",
                                                    "state_last"], sort=False):
            acc, acc_t, acc_s = g.correct.mean(), g.baseline_correct.mean(), g.source_correct.mean()
            lo, hi = bootstrap_mean(g.correct.to_numpy(float), g.query_item.to_numpy(),
                                    args.n_boot)
            summ.append({"condition": name, "position": pos, "states": f"{s0}-{s1}",
                         "state": s0, "n": len(g), "accuracy": acc, "ci_low": lo, "ci_high": hi,
                         "target_accuracy": acc_t, "source_accuracy": acc_s,
                         "change": acc - acc_t, "recovery": recovery(acc, acc_t, acc_s),
                         "follows_source": g.follows_source.mean()})
        summ = pd.DataFrame(summ)
        summ.to_csv(run.path("summary.csv"), index=False)
        summary = {"exploratory": True, "design": args.design, "n_pairs": len(pairs),
                   "n_targets": len(targets), "n_layers": L,
                   "target_accuracy": float(np.mean([v > 0 for v in base.values()]))}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(patching({"patching": run.dir}), run.path("patching.png"))
        lines = [f"# Causal patching ({args.design}, {args.model})", "",
                 "**EXPLORATORY (T-044).** Prompt set `" + args.prompt_set + f"`; {len(pairs)} "
                 f"pairs, {len(targets)} targets (unpatched accuracy "
                 f"{summary['target_accuracy']:.3f}). 95% CIs: bootstrap over query items. "
                 "Accuracies are on the target's labels (source_accuracy: how often the "
                 "unpatched source gives the target's correct answer); recovery = share of "
                 "the target-to-source accuracy difference restored; follows_source = the "
                 "patched target gives the source's own answer.", "",
                 summ.drop(columns="state").round(3).to_markdown(index=False), "",
                 "![patching](patching.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
