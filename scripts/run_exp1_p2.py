"""D-023 P2: the demo-order effect, from an Exp 1 behavior run alone.

    uv run python scripts/run_exp1_p2.py --behavior results/<exp1 behavior run>

At the smallest m (2 in the D-010 design): accuracy when the correct answer continues an
alternating or blocked demo-label sequence minus when it breaks one (`analysis.order.
pattern_effect`), with a one-sided within-task permutation p and a category-bootstrap 95% CI.
Also accuracy by m x pattern x pattern answer and for animate vs inanimate pairs, with
category-bootstrap CIs. Needs no neutral reps, learner layer or theory run, so nothing in it is
chosen on the data it reports (review B7); run_exp1_order.py gives the full T-026 analysis.

Outputs: order_effects.csv, easy_pairs.csv, summary.json (`pattern_effect`, `split`), REPORT.md.
"""

from __future__ import annotations

import argparse
import json

from run_exp1_analysis import load_behavior
from run_exp1_order import cell_cis

from icl_geometry import io
from icl_geometry.analysis.exp1 import _merged
from icl_geometry.analysis.order import add_order_columns, pair_type, pattern_effect


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", nargs="+", required=True, help="Exp 1 behavior run dirs")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--desc", default="p2")
    args = ap.parse_args()

    prompts, beh = load_behavior(args.behavior)
    df = add_order_columns(_merged(prompts[prompts.experiment == "exp1"], beh)
                           .reset_index(drop=True))
    split = sorted(df.split.unique())
    if len(split) != 1:
        raise SystemExit(f"behavior spans several splits: {split}")
    df["pair_type"] = [pair_type(s, r) for s, r in zip(df.superordinates, df.related,
                                                        strict=True)]
    m0 = int(df.m.min())

    cfg = io.RunConfig(exp="exp1p2", model=df.model.iloc[0], prompt_set=",".join(args.behavior),
                       desc=args.desc, extra=vars(args) | {"split": split[0], "m": m0})
    with io.Run(cfg) as run:
        pe = pattern_effect(df, m0, n_perm=args.n_perm, n_boot=args.n_boot)
        eff = cell_cis(df, ["m", "pattern", "pattern_answer"], "correct", args.n_boot)
        eff.to_csv(run.path("order_effects.csv"), index=False)
        easy = cell_cis(df, ["pair_type", "m", "pattern_answer"], "correct", args.n_boot)
        easy.to_csv(run.path("easy_pairs.csv"), index=False)
        summary = {"split": split[0], "n_prompts": len(df), "pattern_effect": pe}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        lines = [
            f"# Experiment 1, D-023 P2: the demo-order effect ({cfg.model})", "",
            f"Behavior: {', '.join(f'`{b}`' for b in args.behavior)} ({split[0]}, {len(df)} "
            "prompts). Nothing is selected on these data.", "",
            f"At m = {m0}: accuracy when the answer continues an alternating or blocked label "
            f"sequence minus when it breaks one = **{pe['difference']:+.3f}** "
            f"[{pe['ci95'][0]:+.3f}, {pe['ci95'][1]:+.3f}] (category bootstrap, "
            f"{pe['n_boot']} draws); one-sided within-task permutation p = "
            f"{pe['p_one_sided']:.5f} ({pe['n_perm']} permutations, {pe['n']} prompts).", "",
            "## Accuracy by demo order (category-bootstrap 95% CIs)", "",
            eff.round(3).to_markdown(index=False), "",
            "## By pair type", "", easy.round(3).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
