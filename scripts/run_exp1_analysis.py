"""T-024: Experiment 1, Sorscher theory from neutral reps vs LLM few-shot error.

    uv run python scripts/run_exp1_analysis.py --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<val run> results/<test run> [--select-split val --eval-split test]

With only validation behavior available (the pilot), run with `--select-split val
--eval-split val`; the report is then labelled EXPLORATORY (layer chosen and evaluated on the
same split; no headline claims).

Primary statistic (D-016): Spearman rho between theory error and LLM soft error across tasks
*within* each m, averaged over m. The report also gives the pooled rho next to the rho of m
alone, the noise ceiling, absolute agreement (MAE, SNR gain), learning-curve slopes and the
held-out R^2 gain over the baselines.

Outputs go to a new run directory: tasks.parquet (per layer x task), layer_profile.csv,
learning_curves.csv, baselines.csv, summary.json, REPORT.md and figures.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_learning_curves, exp1_rho_by_layer, exp1_scatter
from scipy.stats import norm

from icl_geometry import io
from icl_geometry.analysis.exp1 import (
    ERROR_MEASURES,
    add_m_dummies,
    bootstrap_ci,
    category_permutation_null,
    fit_snr_gain,
    incremental_r2,
    item_features,
    learning_curve_table,
    learning_slopes,
    llm_task_errors,
    permutation_null,
    spearman,
    spearman_by,
    spearman_within,
    split_half_reliability,
    theory_table,
)
from icl_geometry.models.neutral import find_neutral_cache
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

BASELINE_FEATURES = ["related", "zipf_query", "zipf_demos", "n_tokens_query"]


def load_behavior(run_dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    beh, prompts = [], []
    for d in run_dirs:
        d = io.REPO_ROOT / d
        cfg = io.RunConfig.from_yaml(d / "config.yaml")
        beh.append(pd.read_parquet(d / "behavior.parquet"))
        prompts.append(pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set)))
    return pd.concat(prompts, ignore_index=True), pd.concat(beh, ignore_index=True)


def neutral_reps(model: str):
    d = find_neutral_cache(model)
    states = np.load(d / "states.npy", mmap_mode="r")
    index = pd.read_parquet(d / "index.parquet")
    return states, dict(zip(index.item, index.row, strict=True)), d


def layer_profile(df: pd.DataFrame, err: str) -> pd.DataFrame:
    rows = []
    for layer, g in df.groupby("layer"):
        g = g.assign(neg_signal=-g.signal)
        row = {"layer": int(layer),
               "rho_within_m": spearman_within(g, "theory_error", err),
               "rho_pooled": spearman(g.theory_error, g[err]),
               "rho_signal_within_m": spearman_within(g, "neg_signal", err),
               "rho_proto_within_m": np.nan, "rho_theory_vs_proto_within_m": np.nan}
        if "proto_error" in g and g.proto_error.notna().any():
            row["rho_proto_within_m"] = spearman_within(g, "proto_error", err)
            row["rho_theory_vs_proto_within_m"] = spearman_within(g, "theory_error",
                                                                  "proto_error")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--behavior", nargs="+", required=True, help="run dirs with behavior")
    ap.add_argument("--select-split", default="val")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--error", default="soft_error", choices=ERROR_MEASURES,
                    help="LLM error for the rank statistics (D-016)")
    ap.add_argument("--calib-error", default="error", choices=ERROR_MEASURES,
                    help="LLM error for absolute agreement with the theory (MAE, SNR gain)")
    ap.add_argument("--n-draws", type=int, default=200, help="Monte Carlo prototype draws")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--geometry-items", default="all", choices=["split", "all"],
                    help="estimate manifolds from all items (default: neutral reps involve no "
                    "behavior, so this does not leak) or only the prompt split's items")
    ap.add_argument("--knowledge", default=None, help="short model name: estimate manifolds "
                    "only from items that pass its knowledge check (D-020); use it when the "
                    "prompt sets were generated with the same filter")
    ap.add_argument("--equal-p-draws", type=int, default=10,
                    help="sensitivity: draws of every category subsampled to the smallest "
                    "category's size (Eq. 1's dimension term tracks category size; review C5)")
    ap.add_argument("--desc", default=None, help="run-id suffix (default: analysis or "
                    "exploratory); use 'smoke' for plumbing checks")
    args = ap.parse_args()
    exploratory = args.select_split == args.eval_split
    err, cerr = args.error, args.calib_error

    prompts, beh = load_behavior(args.behavior)
    prompts = prompts[prompts.experiment == "exp1"]
    states, row_of, cache = neutral_reps(args.model)
    domains = load_domains()
    items = exp1_items(PromptConfig(name="x", experiment="exp1", split="val",
                                    knowledge=args.knowledge), domains)
    features = item_features(args.model)

    cfg = io.RunConfig(exp="exp1", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc or ("exploratory" if exploratory else "analysis"),
                       extra=vars(args) | {"neutral_cache": str(cache)})
    with io.Run(cfg) as run:
        results, profiles, noise = {}, [], {}
        for split in sorted({args.select_split, args.eval_split}):
            p = prompts[prompts.split == split]
            tasks = llm_task_errors(p, beh, features)
            if tasks.empty:
                raise SystemExit(f"no exp1 behavior for split {split}")
            missing = {err, cerr} - set(tasks.columns)
            if missing:
                raise SystemExit(f"behavior has no {sorted(missing)} (run with calibrate: true)")
            noise[split] = split_half_reliability(p, beh, err)
            cats = sorted(set(tasks.a) | set(tasks.b))
            pool = items if args.geometry_items == "all" else items[items.split == split]
            per_layer = []
            for layer in range(states.shape[2]):
                reps = {}
                for c in cats:
                    its = pool[pool.category == c].item
                    reps[c] = states[[row_of[i] for i in its], :, layer].astype(np.float64).mean(1)
                th = theory_table(reps, tasks, n_draws=args.n_draws if split == args.eval_split
                                  else 0)
                th = th.merge(tasks, on=["a", "b", "m"])
                th["layer"] = layer
                per_layer.append(th)
            df = pd.concat(per_layer, ignore_index=True)
            df["split"] = split
            df["neg_signal"] = -df.signal
            results[split] = df
            profiles.append(layer_profile(df, err).assign(split=split))
        profile = pd.concat(profiles, ignore_index=True)
        profile.to_csv(run.path("layer_profile.csv"), index=False)
        io.write_parquet(pd.concat(results.values(), ignore_index=True), run.path("tasks.parquet"))

        # ---------------- primary statistic at the layer selected on select-split ----------
        sel = profile[profile.split == args.select_split]
        best = int(sel.loc[sel.rho_within_m.idxmax(), "layer"])
        ev = results[args.eval_split]
        evb = ev[ev.layer == best].reset_index(drop=True)
        fit = results[args.select_split]
        fitb = fit[fit.layer == best].reset_index(drop=True)
        nb = args.n_boot

        def within(x):
            return lambda d: spearman_within(d, x, err)

        rho = spearman_within(evb, "theory_error", err)
        ci = bootstrap_ci(evb, within("theory_error"), nb)
        # primary null: categories relabelled on the theory side (review B2); the older
        # task-permutation null is kept for reference only (too narrow: tasks share categories)
        null = category_permutation_null(evb, "theory_error", err, n_perm=args.n_perm)
        null = null[np.isfinite(null)]
        p_perm = float((np.sum(null >= rho) + 1) / (len(null) + 1))
        null_task = permutation_null(evb, "theory_error", err, n_perm=args.n_perm)

        # ---------------- sensitivity: equal items per category (review C5) ---------------
        # Eq. 1's dimension term grows with the number of items P that estimate a manifold, and
        # P differs between categories; with every category subsampled to the smallest P, a
        # rho that survives does not come from category size. Same layer, same tasks.
        eval_pool = items if args.geometry_items == "all" else items[items.split == args.eval_split]
        eval_pool = eval_pool[eval_pool.category.isin(set(evb.a) | set(evb.b))]
        p_min = int(eval_pool.groupby("category").size().min())
        rng_p = np.random.default_rng(0)
        eq_rhos = []
        for _ in range(args.equal_p_draws):
            reps = {}
            for c, g in eval_pool.groupby("category"):
                its = rng_p.choice(g.item.to_numpy(), p_min, replace=False)
                reps[c] = states[[row_of[i] for i in its], :, best].astype(np.float64).mean(1)
            th = theory_table(reps, evb[["a", "b", "m"]]).merge(
                evb[["a", "b", "m", err]], on=["a", "b", "m"])
            eq_rhos.append(spearman_within(th, "theory_error", err))
        equal_p = {"p_per_category": p_min, "n_draws": len(eq_rhos),
                   "rho_mean": float(np.mean(eq_rhos)) if eq_rhos else float("nan"),
                   "rho_min": float(np.min(eq_rhos)) if eq_rhos else float("nan"),
                   "rho_max": float(np.max(eq_rhos)) if eq_rhos else float("nan"),
                   "rho_full_categories": rho}

        # ---------------- baselines (within-m rho; held-out R^2 gain) ----------------------
        ev0 = ev[ev.layer == 0].reset_index(drop=True)
        preds = [("theory, selected layer", evb, "theory_error"),
                 ("theory, layer 0 (embeddings)", ev0, "theory_error"),
                 ("centroid distance only (-signal)", evb, "neg_signal"),
                 ("related (same superordinate)", evb, "related"),
                 ("Zipf frequency, query", evb, "zipf_query"),
                 ("Zipf frequency, demos", evb, "zipf_demos"),
                 ("query token count", evb, "n_tokens_query")]
        if "proto_error" in evb:
            preds.insert(1, ("prototype simulation, selected layer", evb, "proto_error"))
        brows = []
        for name, d, col in preds:
            lo, hi = bootstrap_ci(d, within(col), nb)
            brows.append({"predictor": name, "column": col,
                          "rho_within_m": spearman_within(d, col, err), "ci_low": lo,
                          "ci_high": hi})
        baselines = pd.DataFrame(brows)
        baselines.to_csv(run.path("baselines.csv"), index=False)
        ms = sorted(set(fitb.m) | set(evb.m))
        mcols = add_m_dummies(fitb, ms)
        add_m_dummies(evb, ms)
        base = mcols + BASELINE_FEATURES
        inc = incremental_r2(fitb, evb, base, ["theory_error"], err, nb)
        inc_signal = incremental_r2(fitb, evb, base, ["neg_signal"], err, nb)

        # ---------------- absolute agreement (calib error vs theory) -----------------------
        alpha = fit_snr_gain(fitb.snr, fitb[cerr])
        evb["theory_error_gain"] = norm.sf(alpha * evb.snr)
        mae = lambda col: lambda d: float(np.mean(np.abs(d[col] - d[cerr])))  # noqa: E731
        calib = {"measure": cerr,
                 "mae_theory": mae("theory_error")(evb),
                 "mae_theory_ci95": bootstrap_ci(evb, mae("theory_error"), nb),
                 "mae_theory_by_m": {int(m): mae("theory_error")(g)
                                     for m, g in evb.groupby("m")},
                 "mean_llm_minus_theory": float(np.mean(evb[cerr] - evb.theory_error)),
                 "snr_gain_alpha": alpha, "snr_gain_fit_split": args.select_split,
                 "mae_theory_gain_fitted": mae("theory_error_gain")(evb)}
        if "proto_error" in evb:
            calib["mae_proto"] = mae("proto_error")(evb)

        # ---------------- m-dependence: learning curves and per-pair slopes ----------------
        lc_cols = list(dict.fromkeys([err, cerr, "theory_error", "theory_error_gain"]
                                     + (["proto_error"] if "proto_error" in evb else [])))
        lc = learning_curve_table(evb, lc_cols, nb)
        lc.to_csv(run.path("learning_curves.csv"), index=False)
        slopes = learning_slopes(evb, [err, "theory_error"])
        rho_slope = spearman(slopes.theory_error, slopes[err])
        rho_slope_ci = bootstrap_ci(slopes, lambda d: spearman(d.theory_error, d[err]), nb)

        summary = {
            "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
            "selected_layer": best, "n_layers_states": int(states.shape[2]),
            "rho": rho, "ci95": ci, "perm_p": p_perm, "null": "category relabelling",
            "n_perm": int(len(null)), "null_95pct": float(np.percentile(null, 95)),
            "null_95pct_task_permutation": float(np.percentile(null_task, 95)),
            "rho_by_m": spearman_by(evb, "theory_error", err),
            "noise_ceiling": noise[args.eval_split],
            "rho_pooled_over_m": spearman(evb.theory_error, evb[err]),
            "rho_pooled_m_only": spearman(-evb.m, evb[err]),
            "baselines_rho_within_m": dict(zip(baselines.predictor, baselines.rho_within_m,
                                               strict=True)),
            "incremental_r2_theory": inc, "incremental_r2_signal_only": inc_signal,
            "absolute_agreement": calib,
            "rho_learning_slope": rho_slope, "rho_learning_slope_ci95": rho_slope_ci,
            "n_slope_directions": len(slopes),
            "equal_items_per_category": equal_p,
            "n_tasks": len(evb), "exploratory": exploratory, "error_measure": err,
            "calib_error_measure": cerr, "geometry_items": args.geometry_items,
        }
        if "proto_error" in evb:
            summary["rho_proto_vs_llm"] = spearman_within(evb, "proto_error", err)
            summary["rho_theory_vs_proto"] = spearman_within(evb, "theory_error", "proto_error")
        run.path("summary.json").write_text(json.dumps(summary, indent=2))

        apply_style()
        for name, fn in (("exp1_rho_by_layer", exp1_rho_by_layer), ("exp1_scatter", exp1_scatter),
                         ("exp1_learning_curves", exp1_learning_curves)):
            save(fn({"exp1": run.dir}), run.path(f"{name}.png"))

        tag = "EXPLORATORY (layer selected and evaluated on the same split)" if exploratory \
            else f"layer selected on {args.select_split}, evaluated on {args.eval_split}"
        nc = noise[args.eval_split]
        lines = [f"# Experiment 1: {args.model}", "", f"**{tag}.**", "",
                 f"Behavior runs: {', '.join(f'`{b}`' for b in args.behavior)}; neutral cache "
                 f"`{io.rel_path(cache)}`; geometry items: {args.geometry_items}; "
                 f"rank error: {err}; absolute error: {cerr}.", "",
                 "## Primary statistic (D-016)", "",
                 f"Spearman ρ within m, averaged over m, at layer {best}: **ρ = {rho:.3f}** "
                 f"[{ci[0]:.3f}, {ci[1]:.3f}], permutation p = {p_perm:.4f} (categories "
                 f"relabelled on the theory side; null 95th percentile "
                 f"{summary['null_95pct']:.3f}; shuffling tasks instead would give "
                 f"{summary['null_95pct_task_permutation']:.3f}, too narrow because tasks "
                 "share categories).", "",
                 f"Noise ceiling: split-half reliability {nc['reliability']:.3f} "
                 f"({nc.get('prompts_per_task', float('nan')):.0f} prompts per task), so no "
                 f"predictor can exceed ρ ≈ {nc['rho_ceiling']:.3f}.", "",
                 f"Sensitivity, every category subsampled to {equal_p['p_per_category']} items "
                 f"(the smallest; {equal_p['n_draws']} draws, same layer): ρ = "
                 f"{equal_p['rho_mean']:.3f} (range {equal_p['rho_min']:.3f} to "
                 f"{equal_p['rho_max']:.3f}).", "",
                 f"For reference only (confounded by m): pooled ρ = "
                 f"{summary['rho_pooled_over_m']:.3f}, and m alone gives pooled ρ = "
                 f"{summary['rho_pooled_m_only']:.3f}.", "",
                 "## Baselines (within-m ρ with LLM error)", "",
                 baselines.round(3).to_markdown(index=False), "",
                 f"Held-out R² gain of theory error over m + {', '.join(BASELINE_FEATURES)}: "
                 f"{inc['gain']:.4f} [{inc['ci95'][0]:.4f}, {inc['ci95'][1]:.4f}] "
                 f"(R² {inc['r2_base']:.3f} → {inc['r2_full']:.3f}). Signal only: "
                 f"{inc_signal['gain']:.4f} [{inc_signal['ci95'][0]:.4f}, "
                 f"{inc_signal['ci95'][1]:.4f}].", "",
                 "## Absolute agreement and m-dependence", "",
                 f"MAE(theory, LLM {cerr}) = {calib['mae_theory']:.3f}; mean LLM − theory = "
                 f"{calib['mean_llm_minus_theory']:.3f}; SNR gain α = {alpha:.2f} (fit on "
                 f"{args.select_split}; α = 1 is the prototype learner), MAE with α = "
                 f"{calib['mae_theory_gain_fitted']:.3f}.", "",
                 f"Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = "
                 f"{rho_slope:.3f} [{rho_slope_ci[0]:.3f}, {rho_slope_ci[1]:.3f}] over "
                 f"{len(slopes)} directions.", "",
                 "```json", json.dumps(summary, indent=2), "```", "",
                 "![rho by layer](exp1_rho_by_layer.png)", "", "![scatter](exp1_scatter.png)",
                 "", "![learning curves](exp1_learning_curves.png)", "",
                 "## Learning curves", "", lc.round(3).to_markdown(index=False), "",
                 "## Layer profile", "", profile.round(3).to_markdown(index=False)]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print(json.dumps(summary, indent=2), "\nrun dir:", run.dir)


if __name__ == "__main__":
    main()
