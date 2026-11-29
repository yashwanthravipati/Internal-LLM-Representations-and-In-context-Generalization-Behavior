"""Decoder vs model: is the right answer linearly readable where the model's own readout fails?
(T-027/T-046; tests the readout-misalignment account of Kirsanov et al. 2025; EXPLORATORY.)

    uv run python scripts/run_readout_alignment.py --run results/<run with cached states> \
        [--decoder ridge|prototype] [--train-on all|other] [--state-step 2]

Needs a behavior run that cached `query_item` and/or `decision` states. No model is run.

For each position and state, an out-of-fold linear decoder of *which label is correct* (folds
keep category pairs (Exp 1) or query items (Exp 2) together) scores every prompt. Label maps are
counterbalanced, so the item's category alone cannot give the answer: a decoder that succeeds
reads the mapped answer. Its accuracy is compared with the model's within strata: m x pattern
answer (Exp 1, T-026: does the decoder get "breaks" prompts right where the model is at 5%?)
and condition x congruence (Exp 2).

`--train-on other` (Exp 1): fit only on prompts whose label sequence has no simple pattern,
so the decoder cannot learn the order heuristic from its training labels.

Late decision states carry the model's own answer (PLAN §5), so there the decoder follows the
model by construction; the question is about the middle layers.

The reported state per position is the one with the best decoder accuracy on these data
(EXPLORATORY), unless `--states` or `--state-from` (a run of this script on val) fixes it in
advance; then only those states are computed (review B7; D-023 secondary).

Outputs: profile.csv, scores.parquet, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import readout_alignment

from icl_geometry import io
from icl_geometry.analysis.incontext import cv_decoder_scores
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.plotting import apply_style, depth, save
from icl_geometry.tasks.prompts import load_domains


def strata(df: pd.DataFrame, exp: str) -> pd.Series:
    if exp == "exp1":
        return "m=" + df.m.astype(str) + " " + df.pattern_answer
    return df.condition + np.where(df.congruent.astype(bool), " congruent", " incongruent")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="behavior run with cached states")
    ap.add_argument("--positions", nargs="+", default=["query_item", "decision"])
    ap.add_argument("--decoder", default="ridge", choices=["ridge", "prototype"])
    ap.add_argument("--train-on", default="all", choices=["all", "other"])
    ap.add_argument("--state-step", type=int, default=2)
    ap.add_argument("--n-folds", type=int, default=5)
    fix = ap.add_mutually_exclusive_group()
    fix.add_argument("--states", default=None,
                     help="position:state,... fixed in advance (from val)")
    fix.add_argument("--state-from", default=None,
                     help="run of this script on val: report its best state per position")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    fixed = None
    if args.states:
        fixed = {p: int(v) for p, v in (x.split(":") for x in args.states.split(","))}
    elif args.state_from:
        src_model = io.RunConfig.from_yaml(io.REPO_ROOT / args.run / "config.yaml").model
        io.require_val_source(args.state_from, src_model, "--state-from")
        prev = json.loads((io.REPO_ROOT / args.state_from / "summary.json").read_text())
        fixed = {p: int(b["state"]) for p, b in prev["best_state_by_position"].items()}
    if fixed is not None and set(args.positions) - set(fixed):
        raise SystemExit(f"no fixed state for {sorted(set(args.positions) - set(fixed))}")

    src = io.REPO_ROOT / args.run
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    meta = json.loads((src / "metadata.json").read_text())
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    df = pd.read_parquet(src / "behavior.parquet").merge(prompts, on="prompt_id")
    exp = df.experiment.unique()
    if len(exp) != 1 or exp[0] not in ("exp1", "exp2"):
        raise SystemExit(f"need one experiment (exp1 or exp2), got {exp}")
    exp = exp[0]
    first_label = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    df["y"] = df.correct_label == df.label_set.map(first_label)
    if exp == "exp1":
        df = add_order_columns(df)
        groups = df.pair.to_numpy()
    else:
        groups = df.query_item.to_numpy()
    if args.train_on == "other":
        if exp != "exp1":
            raise SystemExit("--train-on other needs Exp 1 label sequences")
        train_mask = (df.pattern == "other").to_numpy()
    else:
        train_mask = None
    df["stratum"] = strata(df, exp)
    cache = io.REPO_ROOT / meta["activation_cache"]

    desc = args.desc or f"{args.decoder}-{args.train_on}"
    out_cfg = io.RunConfig(exp="readoutalign", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc=desc, extra=vars(args) | {"source": args.run,
                                                          "experiment": exp})
    with io.Run(out_cfg) as run:
        rows, scores = [], []
        y, correct = df.y.to_numpy(), df.correct.to_numpy().astype(bool)
        for position in args.positions:
            acts, index = io.load_activations(cache, position)
            r = df.prompt_id.map(dict(zip(index.prompt_id, index.row, strict=True))).to_numpy()
            n_states = acts.shape[1]
            for s in (range(0, n_states, args.state_step) if fixed is None
                      else [fixed[position]]):
                X = np.asarray(acts[r, s], dtype=np.float32)
                sc = cv_decoder_scores(X, y, groups, args.decoder, train_mask, args.n_folds)
                dec = (sc > 0) == y
                scores.append(pd.DataFrame({"prompt_id": df.prompt_id, "position": position,
                                            "state": s, "score": sc}))
                g = df.assign(decoder_correct=dec, llm_correct=correct)
                for stratum, sub in [("all", g), *g.groupby("stratum")]:
                    rows.append({
                        "position": position, "state": s, "depth": float(depth(s, n_states)),
                        "stratum": stratum, "n": len(sub),
                        "decoder_accuracy": float(sub.decoder_correct.mean()),
                        "llm_accuracy": float(sub.llm_correct.mean()),
                        "decoder_right_llm_wrong": float((sub.decoder_correct
                                                          & ~sub.llm_correct).mean()),
                        "decoder_wrong_llm_right": float((~sub.decoder_correct
                                                          & sub.llm_correct).mean())})
                print(position, s, round(float(dec.mean()), 3), flush=True)
        prof = pd.DataFrame(rows)
        prof.to_csv(run.path("profile.csv"), index=False)
        io.write_parquet(pd.concat(scores, ignore_index=True), run.path("scores.parquet"))

        best = {}
        for position, p in prof[prof.stratum == "all"].groupby("position"):
            s = (fixed[position] if fixed is not None
                 else int(p.loc[p.decoder_accuracy.idxmax(), "state"]))
            best[position] = {"state": s, "table": prof[(prof.position == position)
                                                        & (prof.state == s)]
                              .drop(columns=["position", "state", "depth"])
                              .to_dict("records")}
        summary = {"exploratory": fixed is None, "state_source": (
                       "selected on these data" if fixed is None
                       else args.state_from or "--states"),
                   "split": sorted(df.split.unique()), "experiment": exp,
                   "decoder": args.decoder,
                   "train_on": args.train_on, "n_prompts": len(df),
                   "n_states": int(n_states), "best_state_by_position": best}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))

        apply_style()
        save(readout_alignment({"align": run.dir}), run.path("readout_alignment.png"))
        lines = [f"# Decoder vs model ({exp}, {cfg.model})", "",
                 ("**EXPLORATORY.** " if fixed is None else
                  f"States fixed in advance ({summary['state_source']}). ")
                 + "Out-of-fold linear decoder of which label is correct, "
                 f"`{args.decoder}`, trained on {args.train_on} prompts; source `{args.run}`; "
                 f"{len(df)} prompts. Strata: "
                 + ("m x pattern answer (T-026)." if exp == "exp1"
                    else "condition x congruence."), ""]
        for position, b in best.items():
            lines += [f"## {position}: {'best' if fixed is None else 'fixed'} state "
                      f"{b['state']}", "",
                      pd.DataFrame(b["table"]).round(3).to_markdown(index=False), ""]
        lines += ["Full profile: `profile.csv`.", "", "![alignment](readout_alignment.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
