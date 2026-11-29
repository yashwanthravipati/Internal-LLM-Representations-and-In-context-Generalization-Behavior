"""Does human conceptual geometry predict the model's in-context difficulty? (D-026, T-029;
EXPLORATORY on val.)

    uv run python scripts/run_exp1_human_geometry.py --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<exp1 behavior run> --knowledge qwen3.5-2b-base

Needs the THINGS files (scripts/fetch_things.py) and the model's neutral cache; no model is run.
Items are matched to THINGS concepts (analysis/human_geometry.py); only categories with at
least --min-items matched items are used, and the tasks are restricted to pairs of them. On that
common set:

* Eq. 1 from each category's matched items in the THINGS embedding (human geometry), and from
  the same items' neutral LLM states at every layer (LLM geometry); the D-016 statistic of each
  against the LLM's soft error, with category-bootstrap CIs and the paired difference (human -
  LLM at the LLM's best layer on these data, or at --layer if given);
* representational similarity between the LLM's neutral states and the THINGS embedding by
  layer (Spearman between correlation-distance RDMs).

Outputs: comparison.csv, rsa.csv, tasks.parquet (SNR per representation, input to
run_exp1_sequence_theory.py with --representation human), summary.json, REPORT.md, a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_human_geometry
from run_exp1_analysis import load_behavior, neutral_reps

from icl_geometry import io
from icl_geometry.analysis.exp1 import (
    _merged,
    category_resamples,
    llm_task_errors,
    spearman_within,
    split_half_frame,
    theory_table,
)
from icl_geometry.analysis.human_geometry import load_things, match_items, rsa
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

TASK = ["a", "b", "m"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--behavior", nargs="+", required=True)
    ap.add_argument("--things-dir", default="data/external/things")
    ap.add_argument("--knowledge", default=None, help="as for run_exp1_analysis.py")
    ap.add_argument("--min-items", type=int, default=10)
    ap.add_argument("--layer", type=int, default=None, help="fixed LLM layer (else best here)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--desc", default="human-geometry")
    args = ap.parse_args()

    emb, meta = load_things(io.REPO_ROOT / args.things_dir)
    prompts, beh = load_behavior(args.behavior)
    prompts = prompts[prompts.experiment == "exp1"]
    if prompts.split.nunique() != 1:
        raise SystemExit(f"behavior spans several splits: {sorted(prompts.split.unique())}")
    pool = exp1_items(PromptConfig(name="x", experiment="exp1", split="val",
                                   knowledge=args.knowledge), load_domains())
    found, ambiguous = match_items(sorted(pool.item), meta)
    pool = pool[pool.item.isin(found)]
    counts = pool.groupby("category").size()
    cats = sorted(counts[counts >= args.min_items].index)
    tasks = llm_task_errors(prompts, beh)
    tasks = tasks[tasks.a.isin(cats) & tasks.b.isin(cats)].reset_index(drop=True)
    if tasks.empty:
        raise SystemExit("no tasks left with enough THINGS items per category")
    df = _merged(prompts, beh)
    df = df[df.a.isin(cats) & df.b.isin(cats)]
    ceiling = split_half_frame(df, "soft_error")
    category_items = {c: list(pool[pool.category == c].item) for c in cats}
    states, row_of, neutral_dir = neutral_reps(args.model)

    cfg = io.RunConfig(exp="exp1human", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc, extra=vars(args) | {"neutral_cache": str(neutral_dir)})
    with io.Run(cfg) as run:
        human = {c: emb[[found[i] for i in its]] for c, its in category_items.items()}
        th_h = theory_table(human, tasks[TASK]).merge(tasks[[*TASK, "soft_error"]], on=TASK)
        per = [th_h[[*TASK, "snr", "theory_error"]].assign(representation="human", layer=-1)]
        rows = [{"representation": "human", "layer": -1, "dim": emb.shape[1],
                 "rho_within_m": spearman_within(th_h, "theory_error", "soft_error")}]
        items = sorted(i for its in category_items.values() for i in its)
        H_items = emb[[found[i] for i in items]]
        rsa_rows = []
        for layer in range(states.shape[2]):
            reps = {c: np.asarray(states[[row_of[i] for i in its], :, layer],
                                  dtype=np.float64).mean(1) for c, its in category_items.items()}
            th = theory_table(reps, tasks[TASK]).merge(tasks[[*TASK, "soft_error"]], on=TASK)
            per.append(th[[*TASK, "snr", "theory_error"]].assign(representation="llm",
                                                                  layer=layer))
            rows.append({"representation": "llm", "layer": layer, "dim": states.shape[3],
                         "rho_within_m": spearman_within(th, "theory_error", "soft_error")})
            X = np.asarray(states[[row_of[i] for i in items], :, layer], dtype=np.float64).mean(1)
            rsa_rows.append({"layer": layer, "rsa_spearman": rsa(X, H_items)})
        comp = pd.DataFrame(rows)
        rsa_tab = pd.DataFrame(rsa_rows)
        tt = pd.concat(per, ignore_index=True).assign(split=df.split.iloc[0])
        io.write_parquet(tt, run.path("tasks.parquet"))

        llm = comp[comp.representation == "llm"]
        best = args.layer if args.layer is not None else int(
            llm.loc[llm.rho_within_m.idxmax(), "layer"])
        t = tasks[[*TASK, "soft_error"]].merge(
            th_h[[*TASK, "theory_error"]], on=TASK).merge(
            tt[(tt.representation == "llm") & (tt.layer == best)][[*TASK, "theory_error"]],
            on=TASK, suffixes=("_human", "_llm"))

        def rho(d, col):
            return spearman_within(d, col, "soft_error")

        boots = [(rho(t.iloc[i], "theory_error_human"), rho(t.iloc[i], "theory_error_llm"))
                 for i in category_resamples(t, args.n_boot)]
        b = np.array(boots)
        ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
        result = {"rho_human": rho(t, "theory_error_human"), "ci_human": ci(b[:, 0]),
                  "rho_llm": rho(t, "theory_error_llm"), "ci_llm": ci(b[:, 1]),
                  "difference": rho(t, "theory_error_human") - rho(t, "theory_error_llm"),
                  "ci_difference": ci(b[:, 0] - b[:, 1]), "llm_layer": best}
        comp.to_csv(run.path("comparison.csv"), index=False)
        rsa_tab.to_csv(run.path("rsa.csv"), index=False)
        summary = {"exploratory": args.layer is None, "categories": cats,
                   "n_items": len(items), "n_tasks": len(tasks), "ambiguous_items": ambiguous,
                   "noise_ceiling": ceiling, "selected_layer_by_representation":
                   {"human": -1, "llm": best}, **result,
                   "rsa_best_layer": int(rsa_tab.loc[rsa_tab.rsa_spearman.idxmax(), "layer"])}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_human_geometry({"human": run.dir}), run.path("exp1_human_geometry.png"))
        lines = [f"# Experiment 1: human conceptual geometry (THINGS) vs the model ({args.model})",
                 "", "**EXPLORATORY (D-026)" + (", LLM layer chosen on the same data" if
                                                 args.layer is None else "") + ".** "
                 f"{len(cats)} categories with >= {args.min_items} THINGS items, {len(items)} "
                 f"items, {len(tasks)} tasks; {len(ambiguous)} items left out as ambiguous. "
                 f"Noise ceiling rho {ceiling['rho_ceiling']:.3f}.", "",
                 f"Eq. 1 from human geometry: rho = {result['rho_human']:.3f} "
                 f"[{result['ci_human'][0]:.3f}, {result['ci_human'][1]:.3f}]; from the LLM's "
                 f"neutral states (layer {best}): {result['rho_llm']:.3f} "
                 f"[{result['ci_llm'][0]:.3f}, {result['ci_llm'][1]:.3f}]; difference "
                 f"{result['difference']:+.3f} "
                 f"[{result['ci_difference'][0]:+.3f}, {result['ci_difference'][1]:+.3f}].", "",
                 "## LLM geometry by layer", "", comp.round(3).to_markdown(index=False), "",
                 "## Model-human representational similarity by layer", "",
                 rsa_tab.round(3).to_markdown(index=False), "",
                 "Categories: " + ", ".join(cats) + ".", "",
                 "![human geometry](exp1_human_geometry.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
