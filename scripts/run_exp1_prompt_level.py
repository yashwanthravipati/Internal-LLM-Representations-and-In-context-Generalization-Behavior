"""T-025: prompt-level test of the prototype account of Exp 1 (exploratory extension of H1).

    uv run python scripts/run_exp1_prompt_level.py --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<exp1 behavior run> [--knowledge qwen3.5-2b-base]

For every prompt and layer, computes the margin of three learners on neutral representations
(nearest prototype of the shown demos, nearest shown exemplar, nearest whole-category centroid;
see analysis/prompt_level.py) and relates it to the LLM's margin on the same prompt: Spearman
rho within m, and within task (same pair, direction and m). No model is run.

The layer reported is the one where the demo-prototype margin has the highest within-m rho on
the same data (EXPLORATORY), unless `--layer` or `--layer-from` (a prompt-level run on val)
fixes it in advance; then only that layer is computed (review B7).

Outputs: layer_profile.csv, prompts.parquet (margins at the reported layer), summary.json,
REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_prompt_level
from run_exp1_analysis import load_behavior, neutral_reps

from icl_geometry import io
from icl_geometry.analysis.exp1 import (
    _merged,
    _prompt_features,
    bootstrap_ci,
    item_features,
    permutation_null,
)
from icl_geometry.analysis.prompt_level import (
    MARGINS,
    TASK,
    layer_reps,
    learner_summary,
    mean_task_rho,
    partial_spearman_within,
    prompt_margins,
    spearman_within_groups,
    task_rhos,
)
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

NAMES = {"proto_margin": "prototype of the shown demos",
         "exemplar_margin": "nearest shown exemplar",
         "centroid_margin": "whole-category centroid",
         "related": "related (same superordinate)",
         "zipf_query": "Zipf frequency, query",
         "n_tokens_query": "query token count"}


def within_task_null(df: pd.DataFrame, x: str, y: str, n_perm: int, seed: int = 0) -> np.ndarray:
    """Null of the mean within-task rho: y permuted among the prompts of each task."""
    rng = np.random.default_rng(seed)
    d = df[[*TASK, x, y]].reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in d.groupby(TASK)]
    yv = d[y].to_numpy()
    out = []
    for _ in range(n_perm):
        yp = yv.copy()
        for idx in groups:
            yp[idx] = yv[rng.permutation(idx)]
        out.append(mean_task_rho(task_rhos(d.assign(**{y: yp}), x, y)))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--behavior", nargs="+", required=True, help="run dirs with behavior")
    ap.add_argument("--knowledge", default=None, help="short model name: category centroids "
                    "from items that pass its knowledge check (D-020)")
    ap.add_argument("--outcome", default="margin", choices=["margin", "margin_calibrated"],
                    help="LLM margin toward the correct label")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=200)
    fix = ap.add_mutually_exclusive_group()
    fix.add_argument("--layer", type=int, default=None, help="report this state (from val)")
    fix.add_argument("--layer-from", default=None,
                     help="prompt-level run on val: report its selected layer")
    ap.add_argument("--desc", default="prompt-level")
    args = ap.parse_args()
    y = args.outcome
    fixed = args.layer
    if args.layer_from:
        io.require_val_source(args.layer_from, args.model, "--layer-from")
        fixed = int(json.loads((io.REPO_ROOT / args.layer_from / "summary.json").read_text())[
            "selected_layer"])

    prompts, beh = load_behavior(args.behavior)
    prompts = prompts[prompts.experiment == "exp1"]
    if prompts.split.nunique() != 1:
        raise SystemExit(f"behavior spans several splits: {sorted(prompts.split.unique())}")
    df = _merged(prompts, beh).reset_index(drop=True)
    df = df.join(_prompt_features(df, item_features(args.model)))
    df["related"] = df.related.astype(float)
    states, row_of, cache = neutral_reps(args.model)
    pool = exp1_items(PromptConfig(name="x", experiment="exp1", split="val",
                                   knowledge=args.knowledge), load_domains())
    category_items = {c: list(g.item) for c, g in pool.groupby("category")}
    used = set(df.query_item) | {d["item"] for ds in df.demos for d in ds}
    items = sorted(used | set(pool.item))
    pos = {it: i for i, it in enumerate(items)}

    cfg = io.RunConfig(exp="exp1prompt", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc, extra=vars(args) | {"neutral_cache": str(cache)})
    with io.Run(cfg) as run:
        n_states = states.shape[2]
        prof, margins_by_layer = [], {}
        for layer in (range(n_states) if fixed is None else [fixed]):
            mg = prompt_margins(df, layer_reps(states, row_of, items, layer), pos,
                                category_items)
            d = df[[*TASK, y, "correct"]].join(mg)
            row = {"layer": layer}
            for c in MARGINS:
                row[f"rho_within_m_{c}"] = spearman_within_groups(d, c, y, "m")
                row[f"rho_within_task_{c}"] = mean_task_rho(task_rhos(d, c, y))
            row["partial_proto_given_centroid"] = partial_spearman_within(
                d, "proto_margin", y, "centroid_margin")
            row["partial_centroid_given_proto"] = partial_spearman_within(
                d, "centroid_margin", y, "proto_margin")
            row |= {f"proto_{k}": v for k, v in learner_summary(d, "proto_margin").items()}
            prof.append(row)
            margins_by_layer[layer] = mg
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
                  flush=True)
        prof = pd.DataFrame(prof)
        prof.to_csv(run.path("layer_profile.csv"), index=False)
        best = (fixed if fixed is not None
                else int(prof.loc[prof.rho_within_m_proto_margin.idxmax(), "layer"]))
        d = df.join(margins_by_layer[best])

        # ---------------- reported layer: CIs (category bootstrap) and nulls ----------------
        rows = []
        for c in [*MARGINS, "related", "zipf_query", "n_tokens_query"]:
            lo, hi = bootstrap_ci(d, lambda t, c=c: spearman_within_groups(t, c, y, "m"),
                                  args.n_boot)
            tr = task_rhos(d, c, y)
            tlo, thi = bootstrap_ci(tr, mean_task_rho, args.n_boot)
            rows.append({"predictor": NAMES[c], "column": c,
                         "rho_within_m": spearman_within_groups(d, c, y, "m"),
                         "ci_low": lo, "ci_high": hi, "rho_within_task": mean_task_rho(tr),
                         "task_ci_low": tlo, "task_ci_high": thi})
        table = pd.DataFrame(rows)
        table.to_csv(run.path("predictors.csv"), index=False)
        null_m = permutation_null(d, "proto_margin", y, n_perm=args.n_perm)
        null_task = within_task_null(d, "proto_margin", y, args.n_perm)
        learners = {c: {int(m): learner_summary(g, c) for m, g in d.groupby("m")}
                    for c in ("proto_margin", "centroid_margin")}
        bp = prof[prof.layer == best].iloc[0]
        summary = {
            "exploratory": fixed is None, "outcome": y, "selected_layer": best,
            "layer_source": ("selected on these data" if fixed is None
                             else args.layer_from or "--layer"),
            "n_layers_states": int(n_states), "n_prompts": int(len(d)),
            "n_tasks": int(d.groupby(TASK).ngroups),
            "null_95pct_within_m": float(np.percentile(null_m, 95)),
            "null_95pct_within_task": float(np.percentile(null_task, 95)),
            "partial_proto_given_centroid": float(bp.partial_proto_given_centroid),
            "partial_centroid_given_proto": float(bp.partial_centroid_given_proto),
            "predictors": table.to_dict("records"), "learners_by_m": learners,
        }
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        keep = ["prompt_id", *TASK, "query_item", y, "correct", *MARGINS]
        io.write_parquet(d[keep], run.path("prompts.parquet"))

        apply_style()
        save(exp1_prompt_level({"prompt": run.dir}), run.path("exp1_prompt_level.png"))

        def learner_line(c):
            return "; ".join(
                f"m = {m}: learner {v['learner_accuracy']:.2f}, LLM {v['llm_accuracy']:.2f}, "
                f"same answer {v['agreement']:.2f} (independent: "
                f"{v['agreement_if_independent']:.2f})" for m, v in learners[c].items())

        lines = [
            f"# Experiment 1, prompt level: {args.model}", "",
            ("**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the "
             "highest within-m rho on the same data.**" if fixed is None else
             f"Layer fixed in advance ({summary['layer_source']}); secondary analysis."), "",
            f"Behavior runs: {', '.join(f'`{b}`' for b in args.behavior)}; neutral cache "
            f"`{io.rel_path(cache)}`; LLM outcome: `{y}`; {len(d)} prompts in "
            f"{summary['n_tasks']} tasks.", "",
            f"## Spearman rho with the LLM margin at layer {best}", "",
            "Within m: across all prompts with the same m. Within task: among the prompts of "
            "one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs "
            "from a bootstrap over categories (the inference to use). Permutation null, 95th "
            f"percentile, for the demo prototype: {summary['null_95pct_within_m']:.3f} within "
            "m (prompts shuffled: too narrow, since prompts share categories; a reference "
            f"only), {summary['null_95pct_within_task']:.3f} within task.", "",
            table.drop(columns="column").round(3).to_markdown(index=False), "",
            "Partial rho within m: demo prototype given the category centroid "
            f"{summary['partial_proto_given_centroid']:.3f}; category centroid given the demo "
            f"prototype {summary['partial_centroid_given_proto']:.3f}.", "",
            "## The learners' own answers", "",
            f"Prototype of the shown demos: {learner_line('proto_margin')}.", "",
            f"Whole-category centroid: {learner_line('centroid_margin')}.", "",
            "![by layer](exp1_prompt_level.png)", "",
            "```json", json.dumps({k: v for k, v in summary.items()
                                   if k not in ("predictors", "learners_by_m")}, indent=2,
                                  default=float), "```"]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:16]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
