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
from matplotlib.ticker import MaxNLocator

from icl_geometry import io
from icl_geometry.plotting import (
    GRID,
    INK_MUTED,
    INK_SECONDARY,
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
        # the within-m null shuffles prompts and ignores that they share categories, so it
        # is too low (2026-12-02 review); the within-task null holds the task fixed
        ax.axhline(summ[f"null_95pct_within_{kind}"], color=INK_MUTED, lw=1, ls=":",
                   label="Prompt-shuffle null 95% (too low: shared categories)" if kind == "m"
                   else "Within-task permutation null 95%")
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
    if len(prof) == 1:  # the state was fixed on val: one point per series, so bars
        r = prof.iloc[0]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
        ls = summ["learners"]
        axes[0].bar(range(len(ls)), [r[f"rho_within_m_{c}"] for c in ls],
                    color=SERIES[:len(ls)])
        axes[0].set_xticks(range(len(ls)), ls, fontsize=7)
        axes[0].axhline(0, color=INK_MUTED, lw=0.6)
        axes[0].set(ylabel="Spearman ρ within m",
                    title=f"In-context learners vs the LLM margin (state {int(r.state)})")
        vals = [("m + label only", summ["r2_base"], INK_MUTED),
                ("order alone", summ["r2_order"], ROLE_COLORS["llm"]),
                ("in-context\nmargins alone", r.r2_geometry, ROLE_COLORS["prototype"]),
                ("order + in-context\nmargins", r.r2_order_geometry, ROLE_COLORS["prototype"])]
        axes[1].bar(range(len(vals)), [v[1] for v in vals], color=[v[2] for v in vals])
        axes[1].set_xticks(range(len(vals)), [v[0] for v in vals], fontsize=7)
        axes[1].set(ylabel="Out-of-fold R²", title="Predicting the LLM margin")
        fig.tight_layout()
        return fig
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
    fixed_state = prof.groupby("position").state.nunique().max() == 1
    for ax, pos in zip(axes[0], positions, strict=True):
        p = prof[prof.position == pos]
        if fixed_state:  # one state per position (fixed from val): bars per stratum
            g = p[p.stratum.isin(strata)].set_index("stratum").loc[strata]
            x = np.arange(len(g))
            ax.bar(x - 0.18, g.decoder_accuracy, 0.36, color=SERIES[4], label="decoder")
            ax.bar(x + 0.18, g.llm_accuracy, 0.36, color=ROLE_COLORS["llm"], label="LLM")
            ax.set_xticks(x, [s.replace(" ", "\n", 1) for s in strata], fontsize=7)
            ax.set(title=f"{pos} (state {int(p.state.iloc[0])})", ylim=(0, 1.02))
        else:
            for color, s in zip(SERIES, strata, strict=False):
                g = p[p.stratum == s]
                ax.plot(g.depth, g.decoder_accuracy, color=color, label=s)
                ax.axhline(g.llm_accuracy.iloc[0], color=color, ls="--", lw=0.9)
            ax.set(xlabel="Normalized depth (0 = embeddings)", title=f"{pos}", ylim=(0, 1.02))
        ax.axhline(0.5, color=INK_MUTED, lw=0.6)
    axes[0][0].set_ylabel("Accuracy" if fixed_state else "Decoder accuracy (dashed: LLM)")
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
    most = max(axes[0], key=lambda a: len(a.get_lines()))
    most.legend(fontsize=7, title="answer vs demo pattern", title_fontsize=7)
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
            elif rep == "jspace_random_0":  # the sparsity-matched control (one shown)
                ax.plot(g.layer, g[col], color=ROLE_COLORS["jspace"], ls=":", lw=1.2,
                        label="jspace, random atoms")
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
        lo_hi = summ.states.astype(str).str.split("-")
        summ = summ[lo_hi.str[0] == lo_hi.str[-1]]  # one state at a time (not --exp1-windows)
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


def patching_summary(runs):
    """T-044 analysis (scripts/analyze_patching.py): Exp 1 recovery by patched state, with the
    near-output states shaded; Exp 2 accuracy change and follows-source shift per condition."""
    run = runs["patchanalysis"]
    st = pd.read_csv(run / "exp1_states.csv")
    cond = pd.read_csv(run / "exp2_conditions.csv")
    summ = json.loads((run / "summary.json").read_text())
    n = summ["n_layers"] + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for pos, color, label in (("decision", ROLE_COLORS["llm"], "answer position"),
                              ("query_item", SERIES[2], "query word")):
        g = st[st.position == pos].sort_values("state")
        x = depth(g.state, n)
        ax.plot(x, g.recovery, color=color, marker="o", ms=3, label=label)
        ax.fill_between(x, g.recovery_ci_low, g.recovery_ci_high, color=color, alpha=0.15,
                        lw=0)
    late = summ["exp1"]["late_from"]
    ax.axvspan(depth(late - 0.5, n), 100, color=GRID, alpha=0.6, lw=0,
               label="near the output")
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.set(ylim=(-0.2, 1.1), xlabel="Patched state (normalized depth)",
           ylabel="Share of the accuracy gap restored",
           title="Exp 1: patching in a non-alternating order")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    x = np.arange(len(cond))
    for off, col, color, label in ((-0.18, "change", ROLE_COLORS["llm"], "accuracy change"),
                                   (0.18, "follows_shift", ROLE_COLORS["uncued"],
                                    "follows the source (vs unpatched)")):
        ax.bar(x + off, cond[col], 0.36, color=color, label=label)
        ax.errorbar(x + off, cond[col], yerr=[cond[col] - cond[f"{col}_ci_low"],
                                              cond[f"{col}_ci_high"] - cond[col]],
                    fmt="none", color=INK_MUTED, lw=1)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.set_xticks(x, [c.replace(" <- ", "\n← ") for c in cond.condition], fontsize=7)
    ax.set(ylabel="Change from unpatched", title="Exp 2: patching from another prompt")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def exp1_gap(runs):
    """Exploratory gap split (scripts/run_exp1_gap.py): error of the LLM, the prototype learner
    on the prompt's own demos, the theory and a linear decoder of the LLM's own answer-position
    state, per m and pattern answer; the theory gap's share is printed over each LLM bar."""
    run = runs["gap"]
    g = pd.read_csv(run / "gap.csv")
    gs = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    tl, pl = gs.get("theory_layer"), gs.get("prototype_layer")
    ms = sorted(g.m.unique())
    cells = [(m, pa) for m in ms for pa in ("continues", "breaks", "none")
             if ((g.m == m) & (g.pattern_answer == pa)).any()]
    if all(((g.m == m) & (g.pattern_answer != "all")).sum() <= 1 for m in ms[1:]):
        cells = [(m, pa) for m, pa in cells if m == ms[0]] + [(m, "all") for m in ms[1:]]
    series = [("llm_error", ROLE_COLORS["llm"], "LLM"),
              ("prototype_error", ROLE_COLORS["prototype"],
               "Prototype learner (own demos" + (f", state {pl})" if pl is not None else ")")),
              ("theory_error", ROLE_COLORS["theory"],
               "Theory (Eq. 1" + (f", state {tl})" if tl is not None else ")")),
              ("decoder_error_decision", SERIES[4], "Linear decoder of the LLM's state")]
    series = [s for s in series if s[0] in g]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(series)
    for k, (col, color, label) in enumerate(series):
        xs, ys = [], []
        for x, (m, pa) in enumerate(cells):
            r = g[(g.m == m) & (g.pattern_answer == pa)].iloc[0]
            xs.append(x + (k - (len(series) - 1) / 2) * w)
            ys.append(r[col])
            if col == "llm_error":
                ax.errorbar(xs[-1], r[col], yerr=[[r[col] - r.llm_error_ci_low],
                                                  [r.llm_error_ci_high - r[col]]],
                            color=INK_MUTED, lw=1)
                if pa != "all" and "share_of_gap" in r and np.isfinite(r.share_of_gap):
                    ax.text(xs[-1], r[col] + 0.04, f"{100 * r.share_of_gap:.0f}%", ha="center",
                            fontsize=7, color=INK_MUTED)
        ax.bar(xs, ys, w, color=color, label=label)
    names = {"continues": "answer continues\nthe label pattern",
             "breaks": "answer breaks\nthe label pattern", "none": "no simple\npattern",
             "all": "all prompts"}
    ax.set_xticks(range(len(cells)), [f"m = {m}\n{names[pa]}" for m, pa in cells], fontsize=7)
    ax.set(ylim=(0, 1), ylabel="Error rate",
           title="Where the gap between the model and the theory comes from")
    ax.text(0.01, 0.97, "% over a bar: share of that m's theory gap", transform=ax.transAxes,
            fontsize=7, color=INK_MUTED, va="top")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


def exp1_layer_story(runs):
    """Three views of the answer position at m = 2, by depth: (a) a linear decoder of the correct
    label on the LLM's state (readout_alignment run), against the LLM's own accuracy (dashed);
    (b) how often the lens puts the correct label ahead (label-readout run); (c) how much of the
    accuracy gap patching in a non-alternating order restores (patching analysis). Each panel
    names its split, since the runs come from different splits."""
    align = pd.read_csv(runs["align"] / "profile.csv")
    labels = pd.read_csv(runs["labels"] / "profile.csv")
    lsum = json.loads((runs["labels"] / "summary.json").read_text())
    st = pd.read_csv(runs["patchanalysis"] / "exp1_states.csv")
    psum = json.loads((runs["patchanalysis"] / "summary.json").read_text())

    def split_of(run):
        try:
            return "+".join(sorted(io.run_splits(run))) or "?"
        except (OSError, KeyError, ValueError):
            return "split unknown"

    n = psum["n_layers"] + 1
    colors = {"continues": ROLE_COLORS["congruent"], "breaks": ROLE_COLORS["incongruent"],
              "none": ROLE_COLORS["llm"]}
    names = {"continues": "answer continues the pattern", "breaks": "answer breaks it",
             "none": "no simple pattern"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    ax = axes[0]
    dec = align[align.position == "decision"]
    for pa, color in colors.items():
        g = dec[dec.stratum == f"m=2 {pa}"].sort_values("state")
        if len(g):
            ax.plot(depth(g.state, n), g.decoder_accuracy, color=color, label=names[pa])
            ax.axhline(g.llm_accuracy.iloc[0], color=color, ls="--", lw=0.9)
    ax.set(ylim=(0, 1.02), ylabel="Accuracy (dashed: the LLM itself)",
           title=f"Decoder of the answer state ({split_of(runs['align'])})")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    for pa, color in colors.items():
        g = labels[(labels.m == 2) & (labels.pattern_answer == pa)].sort_values("state")
        if len(g):
            ax.plot(depth(g.state, n), g.correct_leads, color=color, label=names[pa])
    ax.axhline(0.5, color=INK_MUTED, lw=0.6)
    ax.set(ylim=(0, 1.02), ylabel="Share with the correct label ahead",
           title=f"{lsum.get('lens', 'Lens')}: label it is poised to say "
                 f"({split_of(runs['labels'])})")
    ax = axes[2]
    g = st[st.position == "decision"].sort_values("state")
    ax.plot(depth(g.state, n), g.recovery, color=ROLE_COLORS["llm"], marker="o", ms=3)
    ax.fill_between(depth(g.state, n), g.recovery_ci_low, g.recovery_ci_high,
                    color=ROLE_COLORS["llm"], alpha=0.15, lw=0)
    late = psum["exp1"]["late_from"]
    ax.axvspan(depth(late - 0.5, n), 100, color=GRID, alpha=0.6, lw=0)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.set(ylim=(-0.1, 1.1), ylabel="Share of the accuracy gap restored",
           title=f"Patching the answer state ({'+'.join(psum['splits'])})")
    for a in axes:
        a.set_xlabel("Normalized depth (0 = embeddings)")
    fig.tight_layout()
    return fig


def confirmatory_summary(runs):
    """The six pre-registered tests (D-023): estimate and CI per test against its null value
    (P4: the equivalence margin, 90% CI), with the Holm-corrected p."""
    fam = pd.read_csv(runs["confirmatory"] / "family.csv")
    summ = json.loads((runs["confirmatory"] / "summary.json").read_text())
    delta = float(summ.get("frozen", {}).get("h2", {}).get("delta") or np.nan)
    short = {"P1": "Theory error vs LLM error\n(Spearman ρ within m)",
             "P2": "Order effect at m = 2\n(accuracy, continues − breaks)",
             "P3": "Answer position: cued − uncued\n(ΔSNR vs shuffled labels)",
             "P4": "Query item: cued ΔSNR\n(equivalence margin ±δ)",
             "P5": "Shift score predicts correctness\n(AUROC gain)",
             "P6": "Theory + order vs order alone\n(log-likelihood, nats/prompt)"}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.4))
    for ax, (_, r) in zip(axes.flat, fam.iterrows(), strict=False):
        color = ROLE_COLORS["llm"] if r.reject_h0 else INK_MUTED
        ax.errorbar([r.estimate], [0], xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                    fmt="o", color=color, ms=7, capsize=0, elinewidth=2)
        ax.axvline(0, color=INK_MUTED, lw=0.8)
        margin = delta if r.test == "P4" and np.isfinite(delta) else 0.0
        for sign in ((-1, 1) if margin else ()):
            ax.axvline(sign * margin, color=ROLE_COLORS["theory"], lw=1, ls="--")
        lo, hi = min(r.ci_low, 0, -margin), max(r.ci_high, 0, margin)
        pad = 0.15 * (hi - lo or 1)
        ax.set(xlim=(lo - pad, hi + pad), yticks=[], ylim=(-1, 1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(f"{r.test}: {short.get(r.test, r.test)}", fontsize=8, loc="left")
        verdict = "confirmed" if r.reject_h0 else "not confirmed"
        ax.text(0.98, 0.08, f"Holm p = {r.p_holm:.2g} · {verdict}\n{int(100 * r.ci_level)}% CI",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK_MUTED)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Confirmatory tests on the held-out test split (Holm–Bonferroni, α = 0.05)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def exp1_prompt_predictor(runs):
    """Prompt-level predictor (scripts/run_exp1_prompt_predictor.py): test log-likelihood of each
    model relative to order alone, and observed vs predicted error by m and pattern answer."""
    run = runs["promptpred"]
    sc = pd.read_csv(run / "test_scores.csv")
    cal = pd.read_csv(run / "calibration.csv")
    base = sc.set_index("model").loglik["order"]
    # models with the order terms, against order alone (with its m intercept); the P6 reference
    # row has no m term, so "minus order alone" would misstate it: it stays in the table only
    sc = sc[sc.model.str.contains("order") & (sc.model != "order")
            & ~sc.model.str.startswith("P6")].assign(gain=lambda d: d.loglik - base)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.barh(range(len(sc)), sc.gain, color=[ROLE_COLORS["theory"] if m == "theory + order"
                                            else ROLE_COLORS["llm"] if "prior" in m
                                            else ROLE_COLORS["prototype"] for m in sc.model])
    ax.set_yticks(range(len(sc)), sc.model, fontsize=7)
    ax.axvline(0, color=INK_MUTED, lw=0.8)
    ax.set(xlabel="Log-likelihood per prompt minus order (+ m) alone (nats)",
           title="Predicting the LLM's answers (test)")
    ax = axes[1]
    cells = cal[["m", "pattern_answer"]].astype(str).agg(" ".join, axis=1).tolist()
    x = np.arange(len(cal))
    ax.plot(x, cal.observed_error, "o", color=INK_MUTED, ms=9, label="observed")
    shown = [c for c in cal.columns if c.startswith("predicted_error_")
             and c.removeprefix("predicted_error_") in ("theory", "order", "theory + order")]
    shown += [c for c in cal.columns if c.startswith("predicted_error_")
              and c.endswith(" + order") and "theory" not in c and "prior" not in c][:1]
    shown += [c for c in cal.columns if c.startswith("predicted_error_")
              and c.endswith(" + prior + order") and "theory" not in c][:1]
    palette = {"theory": SERIES[4], "order": INK_MUTED,
               "theory + order": ROLE_COLORS["theory"]}  # as in the left panel
    for c in shown:
        name = c.removeprefix("predicted_error_")
        ax.plot(x, cal[c], "_", color=palette.get(name, ROLE_COLORS["llm"] if "prior" in name
                                                  else ROLE_COLORS["prototype"]), ms=16,
                mew=2.5, label=name)
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in cells], fontsize=7)
    ax.set(ylim=(0, 1), ylabel="Error rate", title="Observed vs predicted error (test)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


def steering(runs):
    """D-031 (scripts/run_steering.py): (a) val, the order effect after ablating the order
    direction vs variance-matched random directions, by state; (b) test, accuracy by pattern
    answer per condition; (c) test, the ablation minus the matched controls, 95% CIs."""
    sel = pd.read_csv(runs["select"] / "selection.csv")
    ssum = json.loads((runs["select"] / "summary.json").read_text())
    cond = pd.read_csv(runs["test"] / "conditions.csv")
    beyond = pd.read_csv(runs["test"] / "beyond_matched.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1, 1.1, 1]})

    ax = axes[0]
    ax.plot(sel.state, sel.order_effect, "o-", color=ROLE_COLORS["llm"],
            label="order direction removed")
    ax.plot(sel.state, sel.order_effect_matched, "s--", color=INK_MUTED,
            label="matched random removed")
    ax.axhline(ssum["unablated_order_effect"], color=ROLE_COLORS["theory"], lw=1, ls=":",
               label="unablated")
    ax.axvline(ssum["selected_state"], color=GRID, lw=6, zorder=0)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Residual state", ylabel="Order effect (continues − breaks)",
           title=f"Choosing the state (val): {ssum['selected_state']}")
    ax.legend(fontsize=7, loc="best")

    ax = axes[1]
    groups = {"unablated": cond[cond.condition == "unablated"],
              "order direction removed": cond[cond.condition == "ablated"],
              "matched random*": cond[cond.condition.str.startswith("matched")],
              "isotropic random*": cond[cond.condition.str.startswith("random")],
              "correct-label direction removed*": cond[cond.condition == "category"]}
    colors = dict(zip(groups, [ROLE_COLORS["theory"], ROLE_COLORS["llm"], INK_MUTED, GRID,
                               ROLE_COLORS["prototype"]], strict=True))
    groups = {k: v for k, v in groups.items() if len(v)}
    pas = ["continues", "breaks", "none"]
    w = 0.8 / len(groups)
    for i, (name, g) in enumerate(groups.items()):
        vals = [g[f"accuracy_{pa}"].mean() if f"accuracy_{pa}" in g else np.nan for pa in pas]
        ax.bar(np.arange(len(pas)) + (i - (len(groups) - 1) / 2) * w, vals, w,
               color=colors[name], label=name)
    ax.axhline(0.5, color=INK_MUTED, lw=0.6, ls=":")
    ax.set_xticks(range(len(pas)), [f"answer {p}\nthe pattern" if p != "none" else
                                    "no simple\npattern" for p in pas], fontsize=8)
    n_sub = int(cond[cond.condition.str.startswith("matched")].n.max()) \
        if cond.condition.str.startswith("matched").any() else 0
    ax.set(ylim=(0, 1), ylabel="Accuracy (m = 2)", title="Accuracy by pattern answer (test)")
    ax.set_xlabel(f"* on a {n_sub:,}-prompt subset of the same prompts", fontsize=7,
                  color=INK_MUTED)
    ax.legend(fontsize=6, loc="upper right")

    ax = axes[2]
    names = {"order_effect": "Order effect", "accuracy_breaks": "Accuracy, breaks",
             "accuracy_continues": "Accuracy, continues",
             "accuracy_none": "Accuracy, no pattern", "accuracy": "Accuracy, all"}
    b = beyond.iloc[::-1].reset_index(drop=True)
    for i, r in b.iterrows():
        color = INK_MUTED if r.ci_low <= 0 <= r.ci_high else ROLE_COLORS["llm"]
        ax.errorbar([r.ablated_minus_matched], [i],
                    xerr=[[r.ablated_minus_matched - r.ci_low], [r.ci_high -
                                                                  r.ablated_minus_matched]],
                    fmt="o", color=color, ms=6, capsize=0, elinewidth=1.5)
    ax.axvline(0, color=INK_MUTED, lw=0.8)
    ax.set_yticks(range(len(b)), [names.get(m, m) for m in b.metric], fontsize=8)
    ax.set(xlabel="Order direction minus matched random", title="Beyond the control (test)")
    ax.grid(axis="y", visible=False)
    link = runs["test"] / "theory_link.csv"
    if link.exists():
        ax.set_ylim(-1.4, len(b) - 0.5)  # room for the note below the points
        t = pd.read_csv(link).set_index("condition")
        if {"unablated", "ablated"} <= set(t.index):
            ax.text(0.02, 0.02, "Gap to Eq. 1 error (m = 2):\n"
                    f"unablated {t.gap['unablated']:+.3f}, removed {t.gap['ablated']:+.3f}",
                    transform=ax.transAxes, fontsize=7, color=INK_MUTED, va="bottom")
    fig.tight_layout()
    return fig


def readout_bottleneck(runs):
    """D-035: where the answer is lost, on m = 2 prompts with no simple label pattern (and, in
    a second row, on prompts whose answer breaks the pattern). Per model: a linear decoder of
    the LLM's own states by depth (val profile; test points at the states fixed on val), against
    the theory and the prototype learner on the prompt's own demos (test gap run) and what the
    LLM answers (test). Keys: align (val readout-alignment run), align_test (test run), gap
    (test gap run); a second model with the same keys suffixed `_b`."""
    models = [""] + (["_b"] if "align_b" in runs else [])
    strata = [("m=2 none", "none", "no simple pattern"),
              ("m=2 breaks", "breaks", "answer breaks the pattern")]
    fig, axes = plt.subplots(len(strata), len(models), figsize=(5.2 * len(models), 6.4),
                             sharey=True, squeeze=False)
    for j, sfx in enumerate(models):
        val = pd.read_csv(runs[f"align{sfx}"] / "profile.csv")
        test = pd.read_csv(runs[f"align_test{sfx}"] / "profile.csv")
        gap = (pd.read_csv(runs[f"gap{sfx}"] / "gap.csv") if f"gap{sfx}" in runs else None)
        name = _model(runs[f"align{sfx}"]).split("/")[-1]
        n = _n_states(runs[f"align{sfx}"])
        for i, (stratum, pa, label) in enumerate(strata):
            ax = axes[i][j]
            for pos, color in (("query_item", SERIES[3]), ("decision", SERIES[4])):
                g = val[(val.position == pos) & (val.stratum == stratum)].sort_values("state")
                ax.plot(depth(g.state, n), g.decoder_accuracy, color=color, lw=1.5,
                        label=f"decoder, {pos.replace('_', ' ')} (val)")
                t = test[(test.position == pos) & (test.stratum == stratum)]
                ax.plot(depth(t.state, n), t.decoder_accuracy, "o", color=color, ms=6,
                        label=f"decoder, {pos.replace('_', ' ')} (test)")
            t = test[test.stratum == stratum]
            if len(t):
                ax.axhline(t.llm_accuracy.iloc[0], color=ROLE_COLORS["llm"], lw=2,
                           label="LLM's answers (test)")
            if gap is not None:
                r = gap[(gap.m == 2) & (gap.pattern_answer == pa)]
                if len(r):
                    ax.axhline(1 - r.theory_error.iloc[0], color=ROLE_COLORS["theory"], ls="--",
                               lw=1.2, label="theory, Eq. 1 (test)")
                    ax.axhline(1 - r.prototype_error.iloc[0], color=ROLE_COLORS["prototype"],
                               ls=":", lw=1.5, label="prototype learner, own demos (test)")
            ax.axhline(0.5, color=INK_MUTED, lw=0.6, ls=":")
            ax.set(ylim=(0.2, 1.02), title=f"{name}: m = 2, {label}")
            if i == len(strata) - 1:
                ax.set_xlabel("Normalized depth (0 = embeddings)")
            if j == 0:
                ax.set_ylabel("Accuracy")
    axes[0][-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    return fig


def prior_checks(runs):
    """D-036 (scripts/run_exp1_prior_checks.py): (a) the batch estimate of each fixed context's
    bias against the "N/A" estimate (val); (b) accuracy raw, after each calibration and at the
    best threshold (val fixed context); (c) the prior by m = 2 label order (test); (d) the
    comparator by stratum (test)."""
    run = runs["priorchecks"]
    bt = pd.read_csv(run / "batch_prior.csv")
    summ = json.loads((run / "summary.json").read_text())
    ot = pd.read_csv(run / "order_prior.csv")
    comp = pd.read_csv(run / "comparator.csv")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4),
                             gridspec_kw={"width_ratios": [1, 1.1, 1, 1.4]})
    ax = axes[0]
    ok = bt.bc_first.notna()
    ax.scatter(bt.cf_first[ok], bt.bc_first[ok], s=8, alpha=0.5, color=ROLE_COLORS["llm"])
    lim = np.nanpercentile(np.abs(np.r_[bt.cf_first[ok], bt.bc_first[ok]]), 99)
    ax.plot([-lim, lim], [-lim, lim], color=INK_MUTED, lw=0.8, ls=":")
    b = summ["batch"]
    xs = np.array([-lim, lim])
    ax.plot(xs, b["bc_on_cf_intercept"] + b["bc_on_cf_slope"] * xs, color=ROLE_COLORS["theory"],
            lw=1.2)
    ax.set(xlabel="\"N/A\" prior (first-label log-odds)", ylabel="Batch estimate",
           title=f"Context bias, two estimates (R² {b['bc_cf_r2']:.2f})")
    ax = axes[1]
    vals = [("raw", b["mean_acc_raw"], INK_MUTED), ("N/A", b["mean_acc_cc"],
                                                     ROLE_COLORS["llm"])]
    if "mean_acc_bc_unlab" in b:
        vals.append(("batch\nplain", b["mean_acc_bc_unlab"], SERIES[3]))
    vals += [("batch\nby label", b["mean_acc_bc_loo"], ROLE_COLORS["prototype"]),
             ("best\nthreshold", b["mean_acc_oracle"], GRID)]
    ax.bar(range(len(vals)), [v for _, v, _ in vals], color=[c for _, _, c in vals])
    ax.set_xticks(range(len(vals)), [k for k, _, _ in vals], fontsize=6)
    ax.set(ylim=(0.5, 1), ylabel="Accuracy (val fixed context)",
           title=f"Calibration (AUROC {b['mean_auroc']:.2f})")
    ax = axes[2]
    part = ot.order_part if "order_part" in ot else ot.cf_first
    ax.bar(range(len(ot)), part, color=[ROLE_COLORS["congruent"] if v > 0 else
                                        ROLE_COLORS["incongruent"] for v in part])
    ax.set_xticks(range(len(ot)), ot.seq, fontsize=7)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    lean = f"; standing label lean {ot.label_lean.mean():+.2f}" if "label_lean" in ot else ""
    ax.set(ylabel="Order part of the prior (log-odds to F)",
           title="Prior by label order (m = 2, test)",
           xlabel=f"Demo labels (F = first word){lean}")
    ax = axes[3]
    cols = [("llm", "LLM", ROLE_COLORS["llm"]), ("theory", "theory", ROLE_COLORS["theory"]),
            ("prototype_neutral", "prototype, neutral reps", ROLE_COLORS["prototype"]),
            ("prototype_incontext", "prototype, model's own states", SERIES[3]),
            ("decoder_query_item", "decoder across prompts", SERIES[4])]
    cols = [c for c in cols if c[0] in comp]
    w = 0.8 / len(cols)
    for i, (c, label, color) in enumerate(cols):
        ax.bar(np.arange(len(comp)) + (i - (len(cols) - 1) / 2) * w, comp[c], w, color=color,
               label=label)
    ax.set_xticks(range(len(comp)), [f"m = {m}\n{pa}" for m, pa in
                                     zip(comp.m, comp.pattern_answer, strict=True)], fontsize=7)
    ax.set(ylim=(0, 1.05), ylabel="Accuracy (test)", title="Who gets it right")
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


OBSERVER_MODELS = [("bayesian", "Bayesian observer"), ("simple", "simple observer"),
                   ("switching", "switching observer"), ("prototype + order", "prototype + order"),
                   ("theory + order", "theory + order"),
                   ("measured prior + order", "measured prior + order*")]


def _weight(w: pd.DataFrame, name: str) -> pd.Series:
    return w.set_index("parameter").loc[name]


def observer_summary(runs):
    """D-037 (scripts/run_exp1_observer.py): (a) log-likelihood gain over the order baseline
    (val out of fold, test with category-bootstrap CIs; * = uses the model's own measured
    prior, a reference); (b) prior over-weighting and (c) evidence weight of the Bayesian
    observer per m (val fits, per model); (d) calibration with no extra model runs in the
    fixed-context runs; (e) theory vs the model's sensitivity, error and criterion (test);
    (f) readout efficiency (test). Keys: observer_fit (2B val fit run), observer_test (2B test
    run); optional observer_fit_b (second model's fit run) and observer_test_fixedctx (a test
    run with --fixedctx, for the test fixed-context calibration)."""
    fits = [runs["observer_fit"]] + ([runs["observer_fit_b"]] if "observer_fit_b" in runs else [])
    test = runs["observer_test"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    ax = axes[0][0]
    val = pd.read_csv(runs["observer_fit"] / "observers_val.csv").set_index("model")
    gains = pd.read_csv(test / "test_gains.csv")
    gains = gains[gains.base == "order"].set_index("full")
    names = [(k, lab) for k, lab in OBSERVER_MODELS if k in val.index]
    x = np.arange(len(names))
    ax.bar(x - 0.18, [val.gain_over_order[k] for k, _ in names], 0.36, color=GRID,
           label="val, out of fold")
    g = gains.reindex([k for k, _ in names])
    ax.errorbar(x + 0.18, g.gain, yerr=[g.gain - g.ci_low, g.ci_high - g.gain], fmt="o",
                color=ROLE_COLORS["llm"], ms=6, capsize=0, elinewidth=1.5, label="test (95% CI)")
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.set_xticks(x, [lab for _, lab in names], rotation=30, ha="right", fontsize=7)
    ax.set(ylabel="Log-lik. gain over order (nats/prompt)", title="Observers vs references")
    ax.legend(fontsize=6)
    for ax, key, title, log in (
            (axes[0][1], "prior_to_evidence_sd", "Prior over-weighting", True),
            (axes[0][2], "evidence_weight", "Evidence efficiency", False)):
        for j, fit in enumerate(fits):
            w = pd.read_csv(fit / "weights.csv")
            model = _model(fit)
            rows = [_weight(w, f"{key}_m{m}") for m in (2, 4)]
            xs = np.arange(2) + (j - (len(fits) - 1) / 2) * 0.25
            est = np.array([r.estimate for r in rows])
            lo, hi = np.array([r.ci_low for r in rows]), np.array([r.ci_high for r in rows])
            ax.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="o", ms=6, capsize=0,
                        elinewidth=1.5, color=ROLE_COLORS.get(model, SERIES[j]),
                        label=model.split("/")[-1] + " (val)")
        ax.set_xticks(range(2), ["m = 2", "m = 4"])
        ax.set_xlim(-0.6, 1.6)
        if log:
            ax.set_yscale("log")
            ax.axhline(1, color=INK_MUTED, lw=0.6, ls=":")
            ax.set(ylabel="SD(prior part) / SD(evidence part)",
                   title=f"{title} (ideal: 0, flat prior)")
        else:
            ax.axhline(1, color=INK_MUTED, lw=0.6, ls=":")
            ax.set(ylabel="Evidence weight (1 = calibrated ideal)", title=title)
        ax.legend(fontsize=6)
    ax = axes[1][0]
    cal_runs = [runs["observer_fit"], test] + ([runs["observer_test_fixedctx"]]
                                               if "observer_test_fixedctx" in runs else [])
    cal = pd.concat([pd.read_csv(r / "calibration.csv").assign(src=r.name) for r in cal_runs])
    cal["data"] = [d + (" (test)" if d == "fixed context" else "") for d in cal.data]
    cal = cal[cal.data.str.startswith("fixed context")]
    cols = [("raw", "raw", INK_MUTED), ("content_free", "N/A (+1 pass)", ROLE_COLORS["llm"]),
            ("sequence_predicted_bias", "label sequence\n(no extra pass)",
             ROLE_COLORS["theory"]),
            ("batch_plain", "batch plain", SERIES[3]),
            ("batch_by_label", "batch by label", ROLE_COLORS["prototype"]),
            ("best_threshold", "best threshold", GRID)]
    cols = [c for c in cols if c[0] in cal]
    w = 0.8 / max(len(cal), 1)
    for i, (_, row) in enumerate(cal.reset_index(drop=True).iterrows()):
        xs = np.arange(len(cols)) + (i - (len(cal) - 1) / 2) * w
        ax.bar(xs, [row[c] for c, _, _ in cols], w, color=[c for _, _, c in cols],
               edgecolor="white", hatch="" if i == 0 else "//",
               label=row.data.replace("fixed context", "fixed ctx"))
    ax.set_xticks(range(len(cols)), [lab.replace("\n", " ") for _, lab, _ in cols], fontsize=6,
                  rotation=30, ha="right")
    ax.set(ylim=(0.5, 1), ylabel="Accuracy", title="Calibration with no extra model runs")
    if len(cal) > 1:
        ax.legend(fontsize=6)
    elif len(cal):
        ax.set_xlabel(cal.data.iloc[0].replace("fixed context", "Fixed context"), fontsize=7)
    ax = axes[1][1]
    sdt = test / "sdt_summary.csv"
    if sdt.exists():
        t = pd.read_csv(sdt)
        y = np.arange(len(t))[::-1]
        ax.errorbar(t.rho_within_m, y, xerr=[t.rho_within_m - t.ci_low,
                                             t.ci_high - t.rho_within_m],
                    fmt="o", color=ROLE_COLORS["theory"], ms=6, capsize=0, elinewidth=1.5)
        ax.set_yticks(y, [c.replace(": ", ":\n") for c in t.comparison], fontsize=5.5)
        ax.axvline(0, color=INK_MUTED, lw=0.6)
        ax.set(xlabel="Spearman within m (test, category bootstrap)",
               title="Theory vs the model's sensitivity and bias")
    else:
        ax.axis("off")
    ax = axes[1][2]
    ro = test / "readout_efficiency.csv"
    if ro.exists():
        r = pd.read_csv(ro)
        groups = list(dict.fromkeys(r.prompts))
        for j, (pos, color) in enumerate((("query_item", SERIES[3]), ("decision", SERIES[4]))):
            g = r[r.position == pos].set_index("prompts").reindex(groups)
            ax.bar(np.arange(len(groups)) + (j - 0.5) * 0.36, g.readout_efficiency, 0.36,
                   color=color, label=f"decoder at {pos.replace('_', ' ')}")
        ax.axhline(1, color=INK_MUTED, lw=0.6, ls=":")
        ax.set_xticks(range(len(groups)), groups, fontsize=7)
        ax.set(ylabel="d'(model) / d'(decoder of its states)",
               title="Readout efficiency (test)")
        ax.legend(fontsize=6)
    else:
        ax.axis("off")
    fig.tight_layout()
    return fig


def observer_orders(runs):
    """D-037 task 6: the frozen sequence prior per label order against the model. Existing
    test prompts (prior measured with "N/A" and the model's mean first-label log-odds, by m);
    with key `observer_new`, the 70-order prompt set built after the freeze (frozen
    predictions of the prior and of accuracy vs measured). Keys: observer_test (test-mode
    run), optional observer_new (test-new run)."""
    t = pd.read_csv(runs["observer_test"] / "orders.csv")
    new = pd.read_csv(runs["observer_new"] / "orders.csv") if "observer_new" in runs else None
    panels = [("existing", m) for m in sorted(t.m.unique())]
    if new is not None:
        panels += [("new prior", 4), ("new accuracy", 4)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False)
    for ax, (kind, m) in zip(axes[0], panels, strict=True):
        if kind == "existing":
            g = t[t.m == m]
            x, ys = g.predicted_prior, [("measured_prior", "\"N/A\" prior", SERIES[0]),
                                        ("model_logodds", "model's log-odds", SERIES[1])]
            title, xl = f"Test prompts, m = {m} ({len(g)} orders)", "Frozen DBM prior"
        elif kind == "new prior":
            g = new
            x, ys = g.predicted_prior_first, [("measured_prior", "\"N/A\" prior", SERIES[0]),
                                              ("model_logodds", "model's log-odds", SERIES[1])]
            title, xl = f"New 70-order set (m = 4, {len(g)} orders)", "Frozen DBM prior"
        else:
            g = new
            x, ys = g.predicted_accuracy, [("accuracy", "accuracy", ROLE_COLORS["llm"])]
            title, xl = "New 70-order set: accuracy", "Frozen Bayesian observer's prediction"
        for col, label, color in ys:
            rho = pd.Series(x.to_numpy()).corr(pd.Series(g[col].to_numpy()), method="spearman")
            ax.scatter(x, g[col], s=14 if len(g) > 10 else 30, color=color, alpha=0.75,
                       label=f"{label} (rho {rho:.2f})")
        if kind == "new accuracy":
            lim = [min(x.min(), g.accuracy.min()), max(x.max(), g.accuracy.max())]
            ax.plot(lim, lim, color=INK_MUTED, lw=0.8, ls=":")
        else:
            ax.axhline(0, color=INK_MUTED, lw=0.6)
            ax.axvline(0, color=INK_MUTED, lw=0.6)
            if len(g) <= 8:
                for xi, yi, s_ in zip(x, g[ys[0][0]], g.seq, strict=True):
                    ax.annotate(s_, (xi, yi), fontsize=6, xytext=(3, 3),
                                textcoords="offset points")
        ax.set(xlabel=xl, ylabel="Observed (first-label log-odds)" if kind != "new accuracy"
               else "Observed accuracy", title=title)
        ax.legend(fontsize=6)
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


def lens_observer(runs):
    """D-038 part A (scripts/run_exp1_lens_observer.py): per m, the standardised effects of the
    observer's sequence prior (e_Q) and category evidence (e_E) on the lens readout margin by
    depth, J-lens with 95% bands and the logit lens dashed, the model's output as end markers
    and the J-lens crossover (where the prior's effect stays above the evidence's) as a line;
    last panel: how closely each lens tracks the model's output. Key: lensobs."""
    run = runs["lensobs"]
    prof = pd.read_csv(run / "profile.csv")
    summ = json.loads((run / "summary.json").read_text())
    n = summ["n_layers"] + 1
    ms = sorted(prof.m.unique())
    sig = {"e_Q": (SERIES[1], "label-order prior"), "e_E": (SERIES[0], "category evidence")}
    fig, axes = plt.subplots(1, len(ms) + 1, figsize=(4.3 * (len(ms) + 1), 3.5))
    for ax, m in zip(axes, ms, strict=False):
        g = prof[prof.m == m]
        for q, (color, label) in sig.items():
            j = g[g.lens == "J-lens"].sort_values("state")
            ax.plot(depth(j.state, n), j[q], color=color, label=f"{label} (J-lens)")
            ax.fill_between(depth(j.state, n), j[f"{q}_ci_low"], j[f"{q}_ci_high"], color=color,
                            alpha=0.18, lw=0)
            lg = g[g.lens == "logit lens"].sort_values("state")
            ax.plot(depth(lg.state, n), lg[q], color=color, ls="--", lw=0.9,
                    label=f"{label} (logit lens)")
            o = g[g.lens == "output"]
            yerr = np.clip([o[q] - o[f"{q}_ci_low"], o[f"{q}_ci_high"] - o[q]], 0, None)
            ax.errorbar(depth(o.state, n), o[q], yerr=yerr, fmt="D", color=color, ms=4,
                        capsize=2)
        cross = summ["by_m"][str(m)]["J-lens"]["crossover_layer"]
        if cross is not None:
            ax.axvline(depth(cross + 1, n), color=INK_MUTED, ls=":", lw=1)
            ax.annotate("order takes over", (depth(cross + 1, n), ax.get_ylim()[1]),
                        fontsize=6, color=INK_MUTED, ha="right", va="top", rotation=90)
        if summ.get("window"):
            w = summ["window"]
            ax.axvspan(depth(min(w) + 0.5, n), depth(max(w) + 1.5, n), color=GRID, alpha=0.5,
                       lw=0)
        ax.axhline(0, color=INK_MUTED, lw=0.6)
        ax.set(xlabel="Normalized depth (diamonds: the model's output)",
               ylabel="Standardised effect on the lens margin",
               title=f"m = {m} ({'+'.join(summ['split'])})")
        if m == ms[0]:  # zoom on the middle layers, where the effects are small
            ins = ax.inset_axes([0.13, 0.42, 0.40, 0.4])
            jz = g[(g.lens == "J-lens") & g.layer.between(8, 15)].sort_values("state")
            for q, (color, _) in sig.items():
                ins.plot(depth(jz.state, n), jz[q], color=color, marker="o", ms=2)
                ins.fill_between(depth(jz.state, n), jz[f"{q}_ci_low"], jz[f"{q}_ci_high"],
                                 color=color, alpha=0.18, lw=0)
            ins.set_ylim(-0.03, 0.1)
            ins.axhline(0, color=INK_MUTED, lw=0.5)
            if summ.get("window"):
                w = summ["window"]
                ins.axvspan(depth(min(w) + 0.5, n), depth(max(w) + 1.5, n), color=GRID,
                            alpha=0.5, lw=0)
            ins.set_title("J-lens, middle layers (zoom)", fontsize=6)
            ins.tick_params(labelsize=5)
    axes[min(1, len(ms) - 1)].legend(fontsize=6, loc="upper left")
    ax = axes[-1]
    for lens, ls in (("J-lens", "-"), ("logit lens", "--")):
        for m, color in zip(ms, (SERIES[6], SERIES[3]), strict=False):
            g = prof[(prof.m == m) & (prof.lens == lens)].sort_values("state")
            ax.plot(depth(g.state, n), g.fidelity, color=color, ls=ls, label=f"{lens}, m = {m}")
    ax.set(ylim=(-0.1, 1.02), xlabel="Normalized depth (0 = embeddings)",
           ylabel="Correlation with the output", title="How closely the lens tracks the answer")
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.legend(fontsize=6)
    fig.tight_layout()
    return fig


def order_size(runs):
    """D-038 part B (scripts/run_exp1_order_size.py): over the 70 new m = 4 orders, (a) the
    model's mean log-odds toward the first label against the frozen DBM prior rescaled with leave
    one order out (and the measured "N/A" prior, the same way); (b) observed accuracy per order
    against the frozen observer and the observer with the prior weight refitted on the other 69
    orders. Key: ordersize."""
    run = runs["ordersize"]
    t = pd.read_csv(run / "orders.csv")
    summ = json.loads((run / "summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    ax = axes[0]
    for col, color, label in (("bias_dbm_loo", SERIES[1], "DBM prior (label order only)"),
                              ("bias_na_prior_loo", SERIES[0], "measured \"N/A\" prior")):
        r = pd.Series(t[col].to_numpy()).corr(pd.Series(t.model_logodds.to_numpy()))
        mae = float(np.mean(np.abs(t[col] - t.model_logodds)))
        ax.scatter(t[col], t.model_logodds, s=16, color=color, alpha=0.75,
                   label=f"{label}: r {r:.2f}, MAE {mae:.2f}")
    lim = [min(t.model_logodds.min(), t.bias_dbm_loo.min()) - 0.2,
           max(t.model_logodds.max(), t.bias_dbm_loo.max()) + 0.2]
    ax.plot(lim, lim, color=INK_MUTED, lw=0.8, ls=":")
    ax.set(xlabel="Predicted (held-out order)", ylabel="Model's lean (first-label log-odds)",
           title="How big is each order's bias?")
    ax.legend(fontsize=6, loc="upper left")
    ax = axes[1]
    primary = summ["primary"]
    for col, color, label in (("acc_frozen", INK_MUTED, "frozen observer"),
                              (f"acc_{primary}", ROLE_COLORS["llm"],
                               f"{primary} refitted (held-out order)")):
        r = pd.Series(t[col].to_numpy()).corr(pd.Series(t.accuracy.to_numpy()))
        ax.scatter(t[col], t.accuracy, s=16, color=color, alpha=0.75, label=f"{label}: r {r:.2f}")
    lim = [min(t.accuracy.min(), t[f"acc_{primary}"].min()) - 0.02, 1.0]
    ax.plot(lim, lim, color=INK_MUTED, lw=0.8, ls=":")
    ax.set(xlabel="Predicted accuracy", ylabel="Observed accuracy",
           title=f"Accuracy per order ({summ['n_orders']} orders, m = 4)")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    return fig


def order_choice(runs):
    """D-039 part B (scripts/run_exp1_order_choice.py): (a) the model's accuracy per label order
    against the observer's predicted lean, with the orders it recommends (most neutral) and
    flags (most biased); (b) accuracy under each order-choosing rule, 95% category-bootstrap
    intervals. Key: orderchoice."""
    run = runs["orderchoice"]
    t = pd.read_csv(run / "orders.csv")
    s = pd.read_csv(run / "strategies.csv")
    summ = json.loads((run / "summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    ax = axes[0]
    colors = {"neutral": ROLE_COLORS["congruent"], "biased": ROLE_COLORS["incongruent"],
              "": INK_MUTED}
    names = {"neutral": "recommended (most neutral)", "biased": "flagged (most biased)",
             "": "other orders"}
    for c in ("", "neutral", "biased"):
        g = t[t.choice.fillna("") == c]
        ax.scatter(g.predicted_lean, g.accuracy, s=18, color=colors[c], alpha=0.8,
                   label=names[c])
    ax.axvline(0, color=INK_MUTED, lw=0.6)
    ax.set(xlabel=f"Observer's predicted lean ({summ['observer']}; label order only)",
           ylabel="Model accuracy on that order", title="Each of the 70 label orders")
    ax.legend(fontsize=6)
    ax = axes[1]
    s = s.reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    ax.barh(y, s.accuracy, color=[ROLE_COLORS["llm"]] * len(s), alpha=0.85)
    ax.errorbar(s.accuracy, y, xerr=np.clip([s.accuracy - s.ci_low, s.ci_high - s.accuracy],
                                            0, None), fmt="none", color=INK_MUTED, capsize=2)
    ax.axvline(summ["observer_guess_accuracy"], color=ROLE_COLORS["prototype"], ls="--", lw=1,
               label="observer's own guess (geometry)")
    ax.set_yticks(y, s.rule, fontsize=7)
    lo = max(0.0, float(s.ci_low.min()) - 0.05)
    ax.set(xlim=(lo, 1.0), xlabel="Model accuracy", title="Choosing the order")
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    return fig


def dbm_params(runs):
    """D-039 part C (scripts/run_exp1_dbm_params.py): R^2 profiles of the model's two DBM
    persistence parameters (each with the other at its best), per fit, with the best value and
    its bootstrap interval; with the run's human_values.csv (parameter, value, label), published
    human/animal values as vertical lines. Key: dbm."""
    prof = pd.read_csv(runs["dbm"] / "profiles.csv")
    fits = pd.read_csv(runs["dbm"] / "fits.csv")
    hpath = runs["dbm"] / "human_values.csv"
    human = pd.read_csv(hpath) if hpath.exists() else None
    titles = {"alpha_t": "Transitions (repeat vs alternate)",
              "alpha_l": "Label identity (which word came recently)"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, par in zip(axes, ("alpha_t", "alpha_l"), strict=True):
        for k, (name, g) in enumerate(prof[prof.parameter == par].groupby("fit", sort=False)):
            top = g.r2_max_over_other.max()
            color = SERIES[k % len(SERIES)]
            ax.plot(g.alpha, g.r2_max_over_other / top if top > 0 else g.r2_max_over_other,
                    color=color, label=name)
            f = fits[fits.fit == name]
            if len(f):  # the best value and its bootstrap interval, just above the curves
                lo, hi = json.loads(str(f[f"{par}_ci"].iloc[0]))
                best = float(f[par].iloc[0])
                ax.errorbar([best], [1.03 + 0.03 * k], xerr=[[best - lo], [hi - best]], fmt="o",
                            color=color, ms=3, capsize=2)
        if human is not None:
            for _, h in human[human.parameter == par].iterrows():
                ax.axvline(h.value, color=INK_MUTED, ls=":", lw=1)
                ax.annotate(h.label, (h.value, 0.05), rotation=90, fontsize=6,
                            color=INK_SECONDARY, ha="right", va="bottom")
        ax.set(xlabel=f"Persistence {par.replace('_', ' ')} (1 = never forgets)", xlim=(0, 1.02),
               title=titles[par])
    axes[0].set_ylabel("R² relative to the best fit")
    axes[1].legend(*axes[0].get_legend_handles_labels(), fontsize=6, loc="lower left")
    fig.tight_layout()
    return fig


def observer_v2(runs):
    """D-039 part A (scripts/run_exp1_observer_v2.py --mode test): on the new 70-order prompt
    set, predicted vs observed per label order, from predictions committed before the run: (a)
    accuracy, frozen observer v1 against v2; (b) the model's lean (mean first-label log-odds)
    against v2's bias map. Key: observerv2."""
    run = runs["observerv2"]
    t = pd.read_csv(run / "orders.csv")
    crit = json.loads((run / "summary.json").read_text())["criteria"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
    ax = axes[0]
    for col, color, label in (("predicted_accuracy_v1", INK_MUTED, "observer v1 (D-037)"),
                              ("predicted_accuracy_v2", ROLE_COLORS["llm"], "observer v2")):
        r = pd.Series(t[col].to_numpy()).corr(pd.Series(t.accuracy.to_numpy()))
        ax.scatter(t[col], t.accuracy, s=16, color=color, alpha=0.75, label=f"{label}: r {r:.2f}")
    lim = [min(t.accuracy.min(), t.predicted_accuracy_v2.min()) - 0.02, 1.0]
    ax.plot(lim, lim, color=INK_MUTED, lw=0.8, ls=":")
    ax.set(xlabel="Predicted accuracy (committed before the run)", ylabel="Observed accuracy",
           title=f"New prompts: accuracy per order ({len(t)} orders)")
    ax.legend(fontsize=6, loc="upper left")
    ax = axes[1]
    r = pd.Series(t.predicted_bias_v2.to_numpy()).corr(pd.Series(t.model_logodds.to_numpy()))
    ax.scatter(t.predicted_bias_v2, t.model_logodds, s=16, color=SERIES[1], alpha=0.75,
               label=f"v2 bias map: r {r:.2f}, MAE {crit['C3']['mae_v2']:.2f} "
                     f"(constant {crit['C3']['mae_constant']:.2f})")
    lim = [min(t.model_logodds.min(), t.predicted_bias_v2.min()) - 0.2,
           max(t.model_logodds.max(), t.predicted_bias_v2.max()) + 0.2]
    ax.plot(lim, lim, color=INK_MUTED, lw=0.8, ls=":")
    ax.set(xlabel="Predicted lean (label order only)", ylabel="Model's lean (first-label log-odds)",
           title="New prompts: size of each order's bias")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    return fig


def ablation(runs):
    """D-040 (scripts/run_ablation.py, run_ablation_observer.py): (a) val scan, each component's
    order push against its evidence score (change in the correct-label margin when it alone is
    mean-ablated at the answer token), the selected habit set and the evidence set marked; (b)
    val, the order effect and accuracy after ablating the top k, against matched random sets;
    (c) test, accuracy by pattern answer on the control subset per condition; (d) test, each
    set's ratio of the observer's prior weight against its ratio of the evidence weight in the
    model's margin (95% CIs; the diagonal: both scaled alike, a shared gain).
    Keys: ablation_select, ablation_test, ablation_obs (optional)."""
    srun, trun = runs["ablation_select"], runs["ablation_test"]
    comps = pd.read_csv(srun / "components.csv")
    ssum = json.loads((srun / "summary.json").read_text())
    sel = pd.read_csv(srun / "selection.csv")
    tcfg = yaml.safe_load((trun / "config.yaml").read_text())["extra"]
    habit = set(tcfg["selected_components"])
    evid = set((tcfg.get("extra_sets") or {}).get("evidence8") or [])
    pr = pd.read_parquet(trun / "prompts.parquet")
    obs = runs.get("ablation_obs")
    fig, axes = plt.subplots(1, 4 if obs else 3, figsize=(16 if obs else 12.5, 3.6))

    ax = axes[0]
    kinds = {"linear": ("linear-attention head", SERIES[0]), "attn": ("attention head", SERIES[1]),
             "mlp": ("MLP", SERIES[2])}
    for kind, (label, color) in kinds.items():
        g = comps[comps.kind == kind]
        ax.scatter(g.order_push, g.evidence, s=9, color=color, alpha=0.6, lw=0, label=label)
    supp = set((tcfg.get("extra_sets") or {}).get("suppress8") or [])
    for names, mk, label in ((habit, "o", "habit set (ablated)"), (evid, "s", "evidence set"),
                             (supp, "^", "evidence suppressors")):
        g = comps[comps.name.isin(names)]
        if len(g):
            ax.scatter(g.order_push, g.evidence, s=40, facecolors="none", edgecolors=INK_SECONDARY,
                       marker=mk, lw=1, label=label)
    ax.axhline(0, color=INK_MUTED, lw=0.6)
    ax.axvline(0, color=INK_MUTED, lw=0.6)
    ax.set(xlabel="Order push (logits; < 0: carries the habit)",
           ylabel="Evidence (logits; < 0: carries evidence)",
           title=f"Each component alone (val, {ssum['n_components']})")
    ax.legend(fontsize=6, loc="best")

    ax = axes[1]
    ax.plot(sel.k, sel.order_effect, "o-", color=ROLE_COLORS["llm"], label="order effect, top k")
    ax.plot(sel.k, sel.order_effect_matched, "s--", color=INK_MUTED, label="order effect, matched")
    ax.plot(sel.k, sel.accuracy, "o-", color=ROLE_COLORS["theory"], label="accuracy, top k")
    ax.plot(sel.k, sel.accuracy_matched, "s:", color=INK_MUTED, label="accuracy, matched")
    ax.axvline(ssum["selected_k"], color=GRID, lw=6, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sel.k.tolist(), [str(k) for k in sel.k])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set(xlabel="Components ablated together (k)", ylabel="Order effect / accuracy",
           title=f"Choosing k (val): {ssum['selected_k']}")
    ax.legend(fontsize=6, loc="best")

    ax = axes[2]
    sub = pr[pr.margin_matched_0.notna()]
    mcols = [c for c in pr if c.startswith("margin_matched_")]
    groups = {"unablated": ["margin_unablated"],
              f"habit set ablated ({len(habit)})": ["margin_ablated"],
              "matched random sets (mean)": mcols}
    colors = [ROLE_COLORS["theory"], ROLE_COLORS["llm"], INK_MUTED]
    for col, label, color in (("margin_evidence8", "evidence carriers (8)",
                               ROLE_COLORS["prototype"]),
                              ("margin_pure_all", "pure habit carriers (all)", SERIES[4]),
                              ("margin_suppress8", "evidence suppressors (8)", SERIES[3])):
        if col in pr:
            groups[label] = [col]
            colors.append(color)
    pas = ["continues", "breaks", "none", "all"]
    w = 0.8 / len(groups)
    for i, (name, cols) in enumerate(groups.items()):
        vals = []
        for pa in pas:
            g = sub if pa == "all" else sub[sub.pattern_answer == pa]
            vals.append(np.mean([(g[c] > 0).mean() for c in cols]))
        ax.bar(np.arange(len(pas)) + (i - (len(groups) - 1) / 2) * w, vals, w, color=colors[i],
               label=name)
    ax.axhline(0.5, color=INK_MUTED, lw=0.6, ls=":")
    ax.set_xticks(range(len(pas)), ["answer\ncontinues", "answer\nbreaks", "no simple\npattern",
                                    "all"], fontsize=8)
    ax.set(ylim=(0, 1.32), ylabel="Accuracy (m = 2)",
           title=f"Test, {len(sub):,} prompts")
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(fontsize=6, loc="upper center", ncol=2)

    if obs:
        ax = axes[3]
        t = pd.read_csv(obs / "profiles_subset.csv")
        t = t[t.condition != "unablated"]

        def style(c):
            if c == "abl":
                return INK_SECONDARY, "o", f"the tested set ({len(habit)})"
            if c.startswith("top"):
                return ROLE_COLORS["llm"], "o", "habit carriers (top k)"
            if c.startswith("matched_"):
                return INK_MUTED, "s", "matched random sets"
            if c.startswith("pure"):
                return SERIES[4], "D", "pure habit carriers"
            if c.startswith("evidence"):
                return ROLE_COLORS["prototype"], "v", "evidence carriers"
            if c.startswith("suppress"):
                return SERIES[3], "^", "evidence suppressors"
            if c == "ref_na_calibrated":
                return INK_SECONDARY, "*", "N/A calibration (reference)"
            return SERIES[6], "P", "other (mid MLPs, k = 32 random)"
        seen = set()
        for _, r in t.iterrows():
            color, mk, label = style(r.condition)
            ax.errorbar(r.rho_E, r.rho_Q, xerr=[[r.rho_E - r.rho_E_ci_low],
                                                [r.rho_E_ci_high - r.rho_E]],
                        yerr=[[r.rho_Q - r.rho_Q_ci_low], [r.rho_Q_ci_high - r.rho_Q]],
                        fmt=mk, color=color, ms=5, lw=0.6, capsize=1.5,
                        label=None if label in seen else label)
            seen.add(label)
        lim = [min(0, t.rho_E.min(), t.rho_Q.min()) - 0.1,
               max(1.5, t.rho_E.max(), t.rho_Q.max()) + 0.1]
        ax.plot(lim, lim, color=GRID, lw=1, zorder=0)
        ax.axhline(1, color=INK_MUTED, lw=0.5, ls=":")
        ax.axvline(1, color=INK_MUTED, lw=0.5, ls=":")
        ax.set(xlabel="Evidence weight, ablated / unablated",
               ylabel="Prior (order) weight, ablated / unablated",
               title="The observer's two weights (test)")
        ax.legend(fontsize=5.5, loc="best")
    fig.tight_layout()
    return fig


FIGURES = {f.__name__: f for f in (
    exp1_rho_by_layer, exp1_scatter, exp1_learning_curves, exp1_prompt_level, exp1_order,
    exp1_incontext, readout_alignment, context_geometry, exp1_label_readout,
    exp1_sequence_theory, exp1_lens_geometry, patching, patching_summary, exp1_gap,
    exp1_layer_story, confirmatory_summary, exp1_prompt_predictor, steering,
    readout_bottleneck, prior_checks, observer_summary, observer_orders, lens_observer,
    order_size, order_choice, dbm_params, observer_v2, ablation,
    exp1_human_geometry,
    exp1_logit,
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
