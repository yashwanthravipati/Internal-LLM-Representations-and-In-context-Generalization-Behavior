"""T-060: regenerate every report figure from saved run artifacts (no model needed).

    uv run python scripts/make_figures.py                                # figures/manifest.yaml
    uv run python scripts/make_figures.py --manifest figures/manifest_smoke.yaml
    uv run python scripts/make_figures.py --only exp1_scatter

Each manifest entry names a figure function below, the run directories it reads, and a
status:

* `final`: goes to figures/<name>.png + .pdf.
* `exploratory`: same place, with an EXPLORATORY corner label.
* `smoke`: goes to figures/smoke/ (gitignored) with a SMOKE TEST watermark. Never report these.

Entries whose runs are not filled in yet (`runs: null` or a path containing `<`) are listed as
PENDING and skipped. Every figure gets a `<name>.source.json` sidecar with the source run IDs,
their git commits and the manifest entry, so each figure traces back to `results/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from icl_geometry import io
from icl_geometry.plotting import (
    GRID,
    INK_MUTED,
    ROLE_COLORS,
    SERIES,
    apply_style,
    banner,
    depth,
    plt,
    save,
    watermark,
)

FIG_DIR = io.REPO_ROOT / "figures"
# Transformer blocks per model; residual states = blocks + 1 (index 0 = embeddings).
MODEL_LAYERS = {"Qwen/Qwen3.5-0.8B": 24, "Qwen/Qwen3.5-2B-Base": 24, "Qwen/Qwen3.5-2B": 24,
                "Qwen/Qwen3.5-9B-Base": 32}
CONDITION_ORDER = ["main", "random_label", "explicit_rule", "ambiguous"]


def _model(run: Path) -> str:
    return io.RunConfig.from_yaml(run / "config.yaml").model


def _n_states(run: Path) -> int:
    return MODEL_LAYERS[_model(run)] + 1


def _ci_errorbar(ax, x, df, color, label, marker="o"):
    ax.errorbar(x, df.value, yerr=[df.value - df.ci_low, df.ci_high - df.value], fmt=marker,
                color=color, ms=6, capsize=0, elinewidth=1.5, label=label)


# ---------------------------------------------------------------------------
# Experiment 1 (H1)
# ---------------------------------------------------------------------------


def exp1_rho_by_layer(runs):
    run = runs["exp1"]
    prof = pd.read_csv(run / "layer_profile.csv")
    summ = json.loads((run / "summary.json").read_text())
    eval_split = io.RunConfig.from_yaml(run / "config.yaml").extra["eval_split"]
    n = summ["n_layers_states"]
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    for split in ("val", "test"):
        pr = prof[prof.split == split]
        if pr.empty:
            continue
        alpha = 1.0 if split == eval_split else 0.45  # the selection split is drawn faded
        ax.plot(depth(pr.layer, n), pr.rho_within_m, color=ROLE_COLORS["theory"],
                alpha=alpha, label=f"Theory ({split})")
        ax.plot(depth(pr.layer, n), pr.rho_signal_within_m, color=INK_MUTED, ls="--",
                alpha=alpha, label=f"Centroid distance only ({split})")
        if pr.rho_proto_within_m.notna().any():
            ax.plot(depth(pr.layer, n), pr.rho_proto_within_m, color=ROLE_COLORS["prototype"],
                    alpha=alpha, label=f"Prototype simulation ({split})")
    ax.axhline(summ["null_95pct"], color=INK_MUTED, lw=1, ls=":", label="Permutation null 95%")
    ceiling = summ["noise_ceiling"]["rho_ceiling"]
    if np.isfinite(ceiling):
        ax.axhline(ceiling, color=ROLE_COLORS["llm"], lw=1, ls="-.",
                   label=f"Noise ceiling ({eval_split})")
    ax.axvline(depth(summ["selected_layer"], n), color=INK_MUTED, lw=1)
    ax.set(xlabel="Normalized depth (0 = embeddings)", ylabel="Spearman ρ within m",
           title="Exp 1: geometry predicts few-shot error, by layer")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig


def _exp1_eval(run: Path) -> tuple[pd.DataFrame, dict]:
    summ = json.loads((run / "summary.json").read_text())
    cfg = io.RunConfig.from_yaml(run / "config.yaml")
    tasks = pd.read_parquet(run / "tasks.parquet")
    ev = tasks[(tasks.split == cfg.extra["eval_split"]) & (tasks.layer == summ["selected_layer"])]
    return ev, summ | {"eval_split": cfg.extra["eval_split"]}


def exp1_scatter(runs):
    """One panel per m: the primary statistic is the rho within m (D-016)."""
    ev, summ = _exp1_eval(runs["exp1"])
    err = summ["error_measure"]
    ms = sorted(ev.m.unique())
    fig, axes = plt.subplots(1, len(ms), figsize=(2.6 * len(ms), 2.9), sharex=True,
                             sharey=True, squeeze=False)
    hi = float(np.nanmax([ev.theory_error.max(), ev[err].max(), 0.5]))
    for ax, m in zip(axes[0], ms, strict=True):
        sub = ev[ev.m == m]
        ax.scatter(sub.theory_error, sub[err], s=10, color=ROLE_COLORS["theory"], alpha=0.6,
                   edgecolors="white", linewidths=0.4)
        ax.plot([0, hi], [0, hi], color=INK_MUTED, lw=1, ls="--", zorder=0)
        r = summ["rho_by_m"].get(str(m), float("nan"))
        ax.set(title=f"m = {m}: ρ = {r:.2f}", xlabel="Theory error")
    axes[0][0].set_ylabel(f"LLM {err.replace('_', ' ')}")
    lo_ci, hi_ci = summ["ci95"]
    fig.suptitle(f"Exp 1 ({summ['eval_split']}, layer {summ['selected_layer']}): ρ within m = "
                 f"{summ['rho']:.2f} [{lo_ci:.2f}, {hi_ci:.2f}]", fontsize=10)
    fig.tight_layout()
    return fig


def exp1_learning_curves(runs):
    run = runs["exp1"]
    summ = json.loads((run / "summary.json").read_text())
    lc = pd.read_csv(run / "learning_curves.csv")
    cerr = summ["calib_error_measure"]
    alpha = summ["absolute_agreement"]["snr_gain_alpha"]
    series = [(cerr, ROLE_COLORS["llm"], "-", f"LLM ({cerr.replace('_', ' ')})"),
              ("theory_error", ROLE_COLORS["theory"], "-", "Theory"),
              ("theory_error_gain", ROLE_COLORS["theory"], "--", f"Theory, SNR × {alpha:.2f}"),
              ("proto_error", ROLE_COLORS["prototype"], "-", "Prototype simulation")]
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    for measure, color, ls, label in series:
        d = lc[lc.measure == measure].sort_values("m")
        if d.empty:
            continue
        ax.plot(d.m, d["mean"], marker="o", ms=4, color=color, ls=ls, label=label)
        ax.fill_between(d.m, d.ci_low, d.ci_high, color=color, alpha=0.15, lw=0)
    ms = sorted(lc.m.unique())
    ax.set(xscale="log", xticks=ms, xticklabels=[str(m) for m in ms],
           xlabel="m (demos per category)", ylabel="Mean error",
           title="Learning curves (mean over tasks, 95% CI)")
    ax.minorticks_off()
    ax.legend(fontsize=7)
    return fig


# ---------------------------------------------------------------------------
# Theory validation (T-022 / T-023)
# ---------------------------------------------------------------------------


def exp1_prompt_level(runs):
    """T-025: rho between each learner's margin and the LLM margin, by depth."""
    run = runs["prompt"]
    prof = pd.read_csv(run / "layer_profile.csv")
    summ = json.loads((run / "summary.json").read_text())
    n = summ["n_layers_states"]
    series = (("proto_margin", "Prototype of the shown demos", SERIES[0]),
              ("exemplar_margin", "Nearest shown exemplar", SERIES[2]),
              ("centroid_margin", "Whole-category centroid", SERIES[1]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, kind, title in ((axes[0], "m", "Within m (all prompts)"),
                            (axes[1], "task", "Within task (same pair and m)")):
        for col, label, color in series:
            ax.plot(depth(prof.layer, n), prof[f"rho_within_{kind}_{col}"], color=color,
                    label=label)
        ax.axhline(summ[f"null_95pct_within_{kind}"], color=INK_MUTED, lw=1, ls=":",
                   label="Permutation null 95%")
        ax.axhline(0, color=INK_MUTED, lw=0.6)
        ax.axvline(depth(summ["selected_layer"], n), color=INK_MUTED, lw=1)
        ax.set(xlabel="Normalized depth (0 = embeddings)", title=title)
    axes[0].set_ylabel("Spearman ρ with the LLM margin")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Exp 1, prompt level: which learner on neutral reps tracks the LLM?",
                 x=0.01, ha="left")
    fig.tight_layout()
    return fig


def exp1_order(runs):
    """T-026: accuracy by demo-label pattern per m (with the prototype learner and the theory
    for reference), and the theory link before and after removing order effects."""
    run = runs["order"]
    eff = pd.read_csv(run / "order_effects.csv")
    gap = pd.read_csv(run / "gap.csv")
    link = pd.read_csv(run / "theory_link.csv")
    ms = sorted(eff.m.unique())
    bars = [("alternating", "continues"), ("alternating", "breaks"), ("blocked", "continues"),
            ("blocked", "breaks"), ("other", "none")]
    colors = {"continues": ROLE_COLORS["congruent"], "breaks": ROLE_COLORS["incongruent"],
              "none": ROLE_COLORS["llm"]}
    fig, axes = plt.subplots(1, len(ms) + 1, figsize=(3.1 * len(ms) + 3.0, 3.3),
                             gridspec_kw={"width_ratios": [1.3] * len(ms) + [1]})
    for ax, m in zip(axes[:-1], ms, strict=True):
        e = eff[eff.m == m].set_index(["pattern", "pattern_answer"])
        for x, key in enumerate(bars):
            if key not in e.index:
                continue
            r = e.loc[key]
            ax.bar(x, r.accuracy, color=colors[key[1]], width=0.7)
            ax.errorbar(x, r.accuracy, yerr=[[r.accuracy - r.ci_low], [r.ci_high - r.accuracy]],
                        color=INK_MUTED, lw=1)
        ref = gap[(gap.m == m) & (gap.pattern_answer == "all")].iloc[0]
        ax.axhline(ref.prototype_accuracy, color=ROLE_COLORS["prototype"], ls="--", lw=1,
                   label="Prototype learner")
        ax.axhline(ref.theory_accuracy, color=ROLE_COLORS["theory"], ls=":", lw=1.2,
                   label="Theory (Eq. 1)")
        ax.axhline(0.5, color=INK_MUTED, lw=0.6)
        ax.set_xticks(range(len(bars)), ["alt.\ncont.", "alt.\nbreaks", "block\ncont.",
                                         "block\nbreaks", "other"], fontsize=7)
        ax.set(ylim=(0, 1.05), title=f"m = {m}: LLM accuracy by demo order")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=7, loc="lower left")
    ax = axes[-1]
    for x, (_, r) in enumerate(link.iterrows()):
        ax.errorbar(x, r.rho, yerr=[[r.rho - r.ci_low], [r.ci_high - r.rho]], fmt="o",
                    color=ROLE_COLORS["theory"], ms=6, capsize=0, elinewidth=1.5)
        ax.plot([x - 0.25, x + 0.25], [r.rho_ceiling] * 2, color=ROLE_COLORS["llm"], lw=1.5)
        ax.plot([x - 0.25, x + 0.25], [r.null_95pct] * 2, color=INK_MUTED, lw=1, ls=":")
    ax.set_xticks(range(len(link)), list(link.measure))
    ax.set(xlim=(-0.6, len(link) - 0.4), ylim=(0, 1), ylabel="Spearman ρ within m",
           title="Theory vs task error")
    ax.text(0.98, 0.97, "— noise ceiling\n··· null 95%", transform=ax.transAxes, ha="right",
            va="top", fontsize=7, color=INK_MUTED)
    fig.tight_layout()
    return fig


def exp1_incontext(runs):
    """T-027: each in-context learner's rho with the LLM margin by depth, and how well order +
    in-context margins predict the LLM margin (out of fold) against order alone."""
    run = runs["incontext"]
    prof = pd.read_csv(run / "layer_profile.csv")
    summ = json.loads((run / "summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for color, c in zip(SERIES, summ["learners"], strict=False):
        axes[0].plot(prof.depth, prof[f"rho_within_m_{c}"], color=color, label=c)
    axes[0].axhline(0, color=INK_MUTED, lw=0.6)
    axes[0].set(xlabel="Normalized depth (0 = embeddings)", ylabel="Spearman ρ within m",
                title="In-context learners vs the LLM margin")
    axes[0].legend(fontsize=7)
    axes[1].plot(prof.depth, prof.r2_order_geometry, color=ROLE_COLORS["prototype"],
                 label="order + in-context margins")
    axes[1].plot(prof.depth, prof.r2_geometry, color=ROLE_COLORS["prototype"], ls="--",
                 label="in-context margins alone")
    axes[1].axhline(summ["r2_order"], color=ROLE_COLORS["llm"], lw=1, label="order alone")
    axes[1].axhline(summ["r2_base"], color=INK_MUTED, lw=1, ls=":", label="m + label only")
    axes[1].set(xlabel="Normalized depth (0 = embeddings)", ylabel="Out-of-fold R²",
                title="Predicting the LLM margin")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def readout_alignment(runs):
    """Decoder vs model accuracy by depth per stratum (dashed: the LLM in the same stratum)."""
    run = runs["align"]
    prof = pd.read_csv(run / "profile.csv")
    positions = list(dict.fromkeys(prof.position))
    strata = [s for s in dict.fromkeys(prof.stratum) if s != "all"]
    fig, axes = plt.subplots(1, len(positions), figsize=(4.6 * len(positions), 3.3),
                             sharey=True, squeeze=False)
    for ax, pos in zip(axes[0], positions, strict=True):
        p = prof[prof.position == pos]
        for color, s in zip(SERIES, strata, strict=False):
            g = p[p.stratum == s]
            ax.plot(g.depth, g.decoder_accuracy, color=color, label=s)
            ax.axhline(g.llm_accuracy.iloc[0], color=color, ls="--", lw=0.9)
        ax.axhline(0.5, color=INK_MUTED, lw=0.6)
        ax.set(xlabel="Normalized depth (0 = embeddings)", title=f"{pos}", ylim=(0, 1.02))
    axes[0][0].set_ylabel("Decoder accuracy (dashed: LLM)")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def context_geometry(runs):
    """In-context minus no-demo separability of the query items, by depth (T-027)."""
    run = runs["ctxgeom"]
    prof = pd.read_csv(run / "profile.csv")
    groups = list(prof.groupby(["condition", "attribute"]).groups)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for color, (cond, attr) in zip(SERIES, groups, strict=False):
        g = prof[(prof.condition == cond) & (prof.attribute == attr)]
        label = f"{cond}, {attr}"
        axes[0].plot(g.depth, g.signal_diff, color=color, label=label)
        axes[0].fill_between(g.depth, g.signal_diff_ci_low, g.signal_diff_ci_high,
                             color=color, alpha=0.15, lw=0)
        axes[1].plot(g.depth, g.loo_accuracy_context, color=color, label=label)
        axes[1].plot(g.depth, g.loo_accuracy_nodemo, color=color, ls="--", lw=0.9)
    axes[0].axhline(0, color=INK_MUTED, lw=0.6)
    axes[0].set(xlabel="Normalized depth (0 = embeddings)",
                ylabel="Δ normalized centroid distance", title="In context minus no demos")
    axes[1].set(xlabel="Normalized depth (0 = embeddings)", ylim=(0.4, 1.02),
                ylabel="Leave-one-out accuracy", title="Nearest centroid (dashed: no demos)")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def exp1_label_readout(runs):
    """T-046: readout margin of the correct label by lens layer, per pattern answer and m."""
    run = runs["labels"]
    prof = pd.read_csv(run / "profile.csv")
    summ = json.loads((run / "summary.json").read_text())
    ms = sorted(prof.m.unique())
    colors = {"continues": ROLE_COLORS["congruent"], "breaks": ROLE_COLORS["incongruent"],
              "none": ROLE_COLORS["llm"]}
    fig, axes = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.2), sharey=True,
                             squeeze=False)
    n = summ["n_layers"] + 1
    for ax, m in zip(axes[0], ms, strict=True):
        for pa, color in colors.items():
            g = prof[(prof.m == m) & (prof.pattern_answer == pa)]
            if len(g):
                ax.plot(depth(g.state, n), g.mean_margin, color=color, label=pa)
        ax.axhline(0, color=INK_MUTED, lw=0.6)
        ax.set(xlabel="Normalized depth (0 = embeddings)", title=f"m = {m} ({summ['lens']})")
    axes[0][0].set_ylabel("Lens logit: correct − incorrect")
    axes[0][-1].legend(fontsize=7, title="answer vs demo pattern", title_fontsize=7)
    fig.tight_layout()
    return fig


def exp1_sequence_theory(runs):
    """Method B: observed vs predicted error by m and pattern answer, per model."""
    run = runs["seqtheory"]
    cal = pd.read_csv(run / "calibration.csv")
    ms = sorted(cal.m.unique())
    models = [("theory", ROLE_COLORS["theory"], "Theory (Eq. 1)"),
              ("theory_alpha", ROLE_COLORS["prototype"], "Theory, fitted gain"),
              ("order", INK_MUTED, "Order only"),
              ("theory + order", ROLE_COLORS["llm"], "Theory + order")]
    fig, axes = plt.subplots(1, len(ms), figsize=(4.0 * len(ms), 3.2), sharey=True,
                             squeeze=False)
    for ax, m in zip(axes[0], ms, strict=True):
        c = cal[cal.m == m].reset_index(drop=True)
        x = np.arange(len(c))
        ax.bar(x, c.observed_error, color=GRID, width=0.7, label="LLM (observed)")
        for j, (k, color, label) in enumerate(models):
            col = f"predicted_error_{k}"
            if col in c:
                ax.scatter(x + (j - 1.5) * 0.12, c[col], color=color, s=18, zorder=3,
                           label=label)
        ax.set_xticks(x, list(c.pattern_answer))
        ax.set(title=f"m = {m}", xlabel="Answer vs demo pattern", ylim=(0, 1))
    axes[0][0].set_ylabel("Error rate")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def exp1_lens_geometry(runs):
    """Method A: theory-vs-LLM rho and order + geometry R^2 by layer, per representation."""
    run = runs["lensgeom"]
    comp = pd.read_csv(run / "comparison.csv")
    summ = json.loads((run / "summary.json").read_text())
    main = {"full": ROLE_COLORS["full"], "jspace": ROLE_COLORS["jspace"],
            "jspace_logit": ROLE_COLORS["logit_span"], "concepts": SERIES[4],
            "concepts_logit": SERIES[3]}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for ax, col, title in ((axes[0], "rho_within_m", "Theory vs LLM error (ρ within m)"),
                           (axes[1], "r2_order_geometry", "Order + learners (out-of-fold R²)")):
        for rep, g in comp.groupby("representation"):
            g = g.sort_values("layer")
            if rep in main:
                ax.plot(g.layer, g[col], color=main[rep], marker="o", ms=3, label=rep)
            elif rep.startswith("pca"):
                ax.plot(g.layer, g[col], color=INK_MUTED, ls="--", lw=1, label=rep)
            else:
                ax.plot(g.layer, g[col], color=GRID, lw=1)
        ax.set(xlabel="Lens layer", title=title)
    ceiling = summ.get("noise_ceiling", {}).get("rho_ceiling")
    if ceiling is not None and np.isfinite(ceiling):
        axes[0].axhline(ceiling, color=ROLE_COLORS["llm"], lw=1, ls="-.", label="noise ceiling")
    axes[0].set_ylabel("Spearman ρ")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def patching(runs):
    """T-044: accuracy after patching. Exp 2: per condition, with the unpatched accuracy and
    how often the answer follows the source. Exp 1 order: per patched state and position."""
    run = runs["patching"]
    summ = pd.read_csv(run / "summary.csv")
    meta = json.loads((run / "summary.json").read_text())
    if meta["design"] == "exp2":
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        x = np.arange(len(summ))
        ax.bar(x - 0.18, summ.accuracy, 0.36, color=ROLE_COLORS["llm"], label="accuracy")
        ax.errorbar(x - 0.18, summ.accuracy, yerr=[summ.accuracy - summ.ci_low,
                                                   summ.ci_high - summ.accuracy],
                    fmt="none", color=INK_MUTED, lw=1)
        ax.bar(x + 0.18, summ.follows_source, 0.36, color=ROLE_COLORS["uncued"],
               label="answer follows the source")
        ax.axhline(meta["target_accuracy"], color=INK_MUTED, ls="--", lw=1, label="unpatched")
        ax.set_xticks(x, [c.replace(" <- ", "\n← ") for c in summ.condition], fontsize=7)
        ax.set(ylim=(0, 1), ylabel="Share of incongruent targets",
               title="Exp 2: interchange interventions")
        ax.legend(fontsize=7)
    else:
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        n = meta["n_layers"] + 1
        for pos, color in (("decision", ROLE_COLORS["llm"]), ("query_item", SERIES[2])):
            g = summ[summ.position == pos].sort_values("state")
            if len(g):
                ax.plot(depth(g.state, n), g.accuracy, color=color, marker="o", ms=3, label=pos)
                ax.fill_between(depth(g.state, n), g.ci_low, g.ci_high, color=color, alpha=0.15,
                                lw=0)
        ax.axhline(summ.target_accuracy.iloc[0], color=ROLE_COLORS["incongruent"], ls="--", lw=1,
                   label="target (answer breaks the pattern)")
        ax.axhline(summ.source_accuracy.iloc[0], color=ROLE_COLORS["congruent"], ls="--", lw=1,
                   label="source (no alternation)")
        ax.set(ylim=(0, 1), xlabel="Patched state (normalized depth)", ylabel="Accuracy",
               title="Exp 1: where does the demo order take over?")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def exp1_human_geometry(runs):
    """D-026: Eq. 1 from human (THINGS) vs LLM geometry, and model-human RSA, by layer."""
    run = runs["human"]
    comp = pd.read_csv(run / "comparison.csv")
    rsa_tab = pd.read_csv(run / "rsa.csv")
    summ = json.loads((run / "summary.json").read_text())
    llm = comp[comp.representation == "llm"].sort_values("layer")
    n = int(llm.layer.max()) + 1
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax = axes[0]
    ax.plot(depth(llm.layer, n), llm.rho_within_m, color=ROLE_COLORS["llm"],
            label="LLM neutral states")
    ax.axhline(summ["rho_human"], color=ROLE_COLORS["theory"], lw=1.5,
               label="human geometry (THINGS)")
    ax.axhspan(*summ["ci_human"], color=ROLE_COLORS["theory"], alpha=0.12, lw=0)
    ceiling = summ.get("noise_ceiling", {}).get("rho_ceiling")
    if ceiling is not None and np.isfinite(ceiling):
        ax.axhline(ceiling, color=INK_MUTED, ls="-.", lw=1, label="noise ceiling")
    ax.set(xlabel="Normalized depth (0 = embeddings)", ylabel="Spearman ρ within m",
           title="Eq. 1 vs the model's error")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(depth(rsa_tab.layer, n), rsa_tab.rsa_spearman, color=ROLE_COLORS["llm"])
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.set(xlabel="Normalized depth (0 = embeddings)", ylabel="RSA (Spearman)",
           title="Model vs human geometry")
    fig.tight_layout()
    return fig


def exp1_logit(runs):
    """D-026: coefficients of the logistic model, category-bootstrap 95% intervals."""
    fe = pd.read_csv(runs["logitmodel"] / "coefficients.csv")
    fe = fe[fe.term != "Intercept"]
    terms = list(dict.fromkeys(fe.term))
    fig, ax = plt.subplots(figsize=(5.8, 0.32 * len(terms) + 1.2))
    for j, (model, color) in enumerate((("with geometry", ROLE_COLORS["llm"]),
                                        ("order only", INK_MUTED))):
        g = fe[fe.model == model].set_index("term")
        y = [terms.index(t) + (j - 0.5) * 0.25 for t in g.index]
        # a percentile interval need not contain the estimate: clip the bars at the point
        lo = (g.estimate - g.boot_ci_low).clip(lower=0)
        hi = (g.boot_ci_high - g.estimate).clip(lower=0)
        ax.errorbar(g.estimate, y, xerr=[lo, hi], fmt="o", color=color, ms=4, capsize=0,
                    label=model)
    ax.axvline(0, color=INK_MUTED, lw=0.6)
    ax.set_yticks(range(len(terms)), terms, fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="Log-odds (estimate, category-bootstrap 95% CI)",
           title="Exp 1: logistic model of the LLM's answers")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def theory_vs_prototype_synthetic(runs):
    df = pd.read_parquet(runs["t022"] / "theory_vs_mc.parquet")
    ms = sorted(df.m.unique())
    fig, axes = plt.subplots(1, len(ms), figsize=(2.75 * len(ms), 3.1), sharex=True,
                             sharey=True)
    labels = {"high_d": "High-D manifolds (flat spectrum)",
              "low_d": "Low-D manifolds (power law)"}
    for ax, m in zip(np.atleast_1d(axes), ms, strict=True):
        for color, kind in zip(SERIES[:2], ("high_d", "low_d"), strict=True):
            sub = df[(df.m == m) & (df.kind == kind)]
            ax.scatter(sub.theory_full, sub.mc_error, s=14, color=color, alpha=0.8,
                       edgecolors="white", linewidths=0.5, label=labels[kind])
        ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=1, ls="--", zorder=0)
        ax.set(title=f"m = {m}", xlabel="Theory error (Eq. 1, full)")
    np.atleast_1d(axes)[0].set_ylabel("Simulated prototype error")
    np.atleast_1d(axes)[0].legend(loc="upper left")
    fig.suptitle("Sorscher theory vs Monte Carlo prototype learning (synthetic manifolds)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def theory_vs_prototype_neutral(runs):
    run = runs["t023"]
    df = pd.read_parquet(run / "theory_vs_mc.parquet")
    layers = sorted(df.layer.unique())
    n = _n_states(run)
    fig, axes = plt.subplots(1, len(layers), figsize=(2.9 * len(layers), 3.1), sharex=True,
                             sharey=True)
    ms = sorted(df.m.unique())
    for ax, layer in zip(np.atleast_1d(axes), layers, strict=True):
        for color, m in zip(SERIES, ms, strict=False):
            sub = df[(df.layer == layer) & (df.m == m)]
            ax.scatter(sub.theory_error, sub.proto_error, s=10, color=color, alpha=0.7,
                       edgecolors="white", linewidths=0.4, label=f"m = {m}")
        ax.plot([0, 0.6], [0, 0.6], color=INK_MUTED, lw=1, ls="--", zorder=0)
        ax.set(title=f"Depth {depth(layer, n):.0f} (state {layer})",
               xlabel="Theory error (Eq. 1, full)")
    np.atleast_1d(axes)[0].set_ylabel("Simulated prototype error")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"Theory vs prototype simulation on neutral item representations "
                 f"({_model(run)})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Experiment 2 (H2, H3)
# ---------------------------------------------------------------------------


def h2_profile(runs):
    df = pd.read_parquet(runs["h2"] / "h2_metrics.parquet")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for col, position in enumerate(("query_item", "decision")):
        g = df[df.position == position].groupby("depth")
        for row, (mc, mu, ylabel) in enumerate((
                ("delta_snr_cued", "delta_snr_uncued", "ΔSNR vs random-label control"),
                ("delta_acc_cued", "delta_acc_uncued", "Δ decoding accuracy vs control"))):
            ax = axes[row, col]
            for role, metric in (("cued", mc), ("uncued", mu)):
                mean = g[metric].mean()
                lo, hi = g[metric].quantile(0.25), g[metric].quantile(0.75)
                ax.plot(mean.index, mean.values, color=ROLE_COLORS[role],
                        label=f"{role} attribute")
                ax.fill_between(mean.index, lo.values, hi.values, color=ROLE_COLORS[role],
                                alpha=0.15, lw=0)
            ax.axhline(0, color=INK_MUTED, lw=1)
            ax.set(ylabel=ylabel, title=position.replace("_", " "))
            if row == 1:
                ax.set_xlabel("Normalized depth (0 = embeddings)")
            ax.legend(fontsize=7)
    fig.suptitle("Exp 2 (H2): shift (cued ΔSNR up, uncued down) vs selection (only the readout "
                 "changes); line = mean over domain × cue × m, band = IQR", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    return fig


def h2_by_cue(runs):
    """One panel per (domain, cued attribute), ordered by behavioral accuracy: ΔSNR at the
    decision position for the cued and uncued attribute, mean over m."""
    run = runs["h2"]
    df = pd.read_parquet(run / "h2_metrics.parquet")
    df = df[df.position == "decision"]
    beh = pd.read_csv(run / "behavior_by_group.csv")
    beh = beh[(beh.condition == "main") & ~beh.congruent]
    acc = beh.groupby(["domain", "cued_attr"]).accuracy.mean().sort_values(ascending=False)
    n = _n_states(run)
    ncols = min(4, len(acc))
    nrows = int(np.ceil(len(acc) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.3 * nrows), sharex=True,
                             sharey=True, squeeze=False)
    for ax, ((domain, cue), a) in zip(axes.flat, acc.items(), strict=False):
        g = df[(df.domain == domain) & (df.cued_attr == cue)].groupby("layer")
        for col, color, label in (("delta_snr_cued", ROLE_COLORS["cued"], "cued"),
                                  ("delta_snr_uncued", ROLE_COLORS["uncued"], "uncued")):
            mean = g[col].mean()
            ax.plot(depth(mean.index, n), mean.values, color=color, label=label)
        ax.axhline(0, color=INK_MUTED, lw=0.8)
        ax.set_title(f"{domain}: {cue}\nincongruent accuracy {a:.2f}", fontsize=8)
    for ax in axes.flat[len(acc):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Normalized depth")
    for ax in axes[:, 0]:
        ax.set_ylabel("ΔSNR vs control")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Exp 2 (H2), decision position, by cued attribute (ordered by how well the "
                 "model learns it)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def h3_auroc(runs):
    run = runs["h3"]
    res = pd.read_csv(run / "h3_results.csv")
    prof = pd.read_csv(run / "layer_profile_val.csv")
    summ = json.loads((run / "summary.json").read_text())
    n = _n_states(run)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.4),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    ax0.plot(depth(prof.layer, n), prof.val_auroc_shift, color=SERIES[0])
    ax0.axhline(0.5, color=INK_MUTED, lw=1, ls=":")
    ax0.axvline(depth(summ["selected_layer"], n), color=INK_MUTED, lw=1)
    ax0.set(xlabel="Normalized depth", ylabel="Val AUROC", title="Layer selection (val only)")
    y = np.arange(len(res))[::-1]
    circular = res.predictors.str.startswith("CIRCULAR")
    for yi, (_, r) in zip(y, res.iterrows(), strict=True):
        color = INK_MUTED if r.predictors.startswith("CIRCULAR") else SERIES[0]
        ax1.errorbar(r.value, yi, xerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt="o",
                     color=color, ms=6, elinewidth=1.5)
    ax1.set_yticks(y, [p.replace("CIRCULAR: ", "circular ref.: ") for p in res.predictors],
                   fontsize=8)
    ax1.axvline(0.5, color=INK_MUTED, lw=1, ls=":")
    if circular.any():
        ax1.axhline(y[circular.to_numpy()].max() + 0.5, color=INK_MUTED, lw=0.6)
    inc = summ["incremental_shift"]
    ax1.set(xlabel="Test AUROC, incongruent queries (95% CI over items)",
            title=f"Held-out prediction; shift gain over full baseline = {inc['gain']:.3f} "
                  f"[{inc['ci_low']:.3f}, {inc['ci_high']:.3f}]")
    ax1.grid(axis="y", visible=False)
    fig.suptitle("Exp 2 (H3): does the representational shift predict generalization?",
                 x=0.01, ha="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Experiment 3 (H4, H5)
# ---------------------------------------------------------------------------


def h4_readout(runs):
    """Rule readout by depth for the J-lens and (optionally) the logit-lens baseline."""
    lenses = [(k, runs[k]) for k in ("jlens", "logit") if k in runs]
    fig, axes = plt.subplots(len(lenses), 2, figsize=(10, 3.2 * len(lenses)), sharex=True,
                             sharey=True, squeeze=False)
    for i, (name, run) in enumerate(lenses):
        res = pd.read_parquet(run / "readout.parquet")
        n_blocks = MODEL_LAYERS[_model(run)]
        for j, pos in enumerate(("query_item", "decision")):
            ax = axes[i, j]
            sub = res[res.position == pos]
            conds = [c for c in CONDITION_ORDER if c in set(sub.condition)]
            for cond in conds + sorted(set(sub.condition) - set(conds)):
                mean = sub[sub.condition == cond].groupby("layer").rule_readout.mean()
                ax.plot(depth(mean.index + 1, n_blocks + 1), mean.values,
                        color=ROLE_COLORS.get(cond, SERIES[4]), label=cond.replace("_", " "))
            ax.axhline(0, color=INK_MUTED, lw=1)
            lens_name = "J-lens" if name == "jlens" else "logit lens (J = I)"
            ax.set(title=f"{lens_name}: {pos.replace('_', ' ')}",
                   ylabel="Rank cued − uncued words")
            if i == len(lenses) - 1:
                ax.set_xlabel("Normalized depth")
            ax.legend(fontsize=7)
    fig.suptitle("Exp 3 (H4): is the demonstrated rule poised for verbalization?", x=0.01,
                 ha="left")
    fig.tight_layout()
    return fig


def h5_auroc(runs):
    run = runs["h5"]
    res = pd.read_csv(run / "h5_auroc.csv")
    n = _n_states(run)
    layers = sorted(res.layer.unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(max(5.5, 3.6 * len(layers)), 3.6),
                             sharey=True,
                             squeeze=False)
    names = ["full", "jspace", "attr_span", "logit_span", "pca_r"]
    for ax, layer in zip(axes[0], layers, strict=True):
        sub = res[res.layer == layer]
        rand = sub[sub.predictors.str.startswith("random_r_")].value
        if len(rand):
            mu, sd = rand.mean(), rand.std(ddof=1) if len(rand) > 1 else 0.0
            ax.axhspan(mu - sd, mu + sd, color=ROLE_COLORS["random_r"], alpha=0.2, lw=0,
                       label="random r-dim (mean ± sd)")
        for x, name in enumerate(names):
            r = sub[sub.predictors == name]
            if len(r):  # the x tick labels name the points; no legend entry needed
                _ci_errorbar(ax, [x], r, ROLE_COLORS[name], None)
        ax.axhline(0.5, color=INK_MUTED, lw=1, ls=":")
        ax.set_xticks(range(len(names)), [s.replace("_", "\n") for s in names], fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.set(title=f"Lens layer {layer} (depth {depth(layer + 1, n):.0f})")
    axes[0, 0].set_ylabel("Test AUROC of shift score")
    axes[0, 0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.suptitle("Exp 3 (H5): J-space vs full states vs dimension-matched baselines", x=0.01,
                 ha="left")
    fig.tight_layout()
    return fig


FIGURES = {f.__name__: f for f in (
    exp1_rho_by_layer, exp1_scatter, exp1_learning_curves, exp1_prompt_level, exp1_order,
    exp1_incontext, readout_alignment, context_geometry, exp1_label_readout,
    exp1_sequence_theory, exp1_lens_geometry, patching, exp1_human_geometry, exp1_logit,
    theory_vs_prototype_synthetic,
    theory_vs_prototype_neutral, h2_profile, h2_by_cue, h3_auroc, h4_readout, h5_auroc)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _resolve_runs(entry: dict) -> dict[str, Path] | None:
    runs = entry.get("runs")
    if not runs or any(v is None or "<" in str(v) for v in runs.values()):
        return None
    return {k: io.REPO_ROOT / v for k, v in runs.items()}


def make_one(entry: dict, fig_dir: Path = FIG_DIR) -> Path | None:
    """Render one manifest entry; None if its runs are not filled in yet."""
    runs = _resolve_runs(entry)
    if runs is None:
        return None
    missing = [str(p) for p in runs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{entry['name']}: missing run dirs {missing}")
    status = entry.get("status", "final")
    if status not in ("final", "exploratory", "smoke"):
        raise ValueError(f"{entry['name']}: unknown status {status!r}")
    apply_style()
    fig = FIGURES[entry.get("fn", entry["name"])](runs)
    out_dir = fig_dir / "smoke" if status == "smoke" else fig_dir
    if status == "smoke":
        watermark(fig, "SMOKE TEST: NOT A RESULT")
    elif status == "exploratory":
        banner(fig, "EXPLORATORY")
    path = save(fig, out_dir / f"{entry['name']}.png", formats=("pdf",))
    sources = {}
    for k, p in runs.items():
        meta = json.loads((p / "metadata.json").read_text())
        rel = p.relative_to(io.REPO_ROOT) if p.is_relative_to(io.REPO_ROOT) else p
        sources[k] = {"run_dir": str(rel), "run_id": meta.get("run_id"),
                      "git_commit": meta.get("git", {}).get("commit"),
                      "status": meta.get("status")}
    (out_dir / f"{entry['name']}.source.json").write_text(
        json.dumps({"figure": entry, "sources": sources}, indent=2, default=str))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(FIG_DIR / "manifest.yaml"))
    ap.add_argument("--only", nargs="*", help="figure names to (re)make")
    args = ap.parse_args()
    entries = yaml.safe_load(Path(args.manifest).read_text())["figures"]
    made, pending = [], []
    for entry in entries:
        if args.only and entry["name"] not in args.only:
            continue
        path = make_one(entry)
        if path is None:
            pending.append(entry["name"])
            print(f"PENDING  {entry['name']} ({entry.get('ticket', '')}): runs not filled in")
        else:
            made.append(path)
            rel = path.relative_to(io.REPO_ROOT) if path.is_relative_to(io.REPO_ROOT) else path
            print(f"made     {rel} [{entry.get('status', 'final')}]")
    print(f"\n{len(made)} made, {len(pending)} pending")


if __name__ == "__main__":
    main()
