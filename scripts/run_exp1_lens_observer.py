"""D-038 part A: where the observer's sequence prior and category evidence enter the lens readout
(EXPLORATORY; no model is run).

    uv run python scripts/run_exp1_lens_observer.py \
        --jlens results/<label-readout run, J-lens> --logit-lens results/<same, logit lens> \
        [--n-boot 1000]

Reads two label-readout runs (`run_exp1_label_readout.py`) of the same Exp 1 behavior run: the
per-prompt readout margin (lens logit of the correct label minus the incorrect one) at the
decision position for every lens layer, under the J-lens and the logit lens. The observer's two
signals come from the frozen D-037 spec (`configs/observer_frozen.yaml`), nothing is refitted:

* Q: the frozen sequence prior's sequence part (the Dynamic Belief Model's transition and
  label-identity log-odds with the content-free fit's weights, without its per-label-set
  intercepts), signed toward the correct label;
* E: the frozen calibrated evidence k * LLR (state and shrinkage of the frozen spec).

Per m and layer, `analysis.lens_profile` regresses the margin on Q and E with one intercept per
label word and reports the standardised effects e_Q, e_E, their difference D = e_Q - e_E (> 0:
the order outweighs the evidence), the share of variance they explain and the lens's fidelity to
the model's output, with category-bootstrap 95% intervals. The J-lens, the logit lens and the
model's output share one bootstrap, so differences between them are paired.

Summaries per lens and m: the first layer whose interval for e_E (evidence onset) or e_Q (prior
onset) is above 0, and the crossover, the first layer from which D's interval stays above 0 to the
last lens layer. The D-038 claims on test use the window of lens layers fixed on val
(`WINDOW`): in the J-lens at m = 2, the mean D over the window is below 0 (the evidence leads)
and the mean e_E above 0, and the J-lens reads the evidence more strongly there than the logit
lens. A test-split run needs a clean tree and the committed frozen observer spec.

Outputs: profile.csv, summary.json, REPORT.md and the `lens_observer` figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import run_exp1_observer as ro
from make_figures import lens_observer

from icl_geometry import io
from icl_geometry.analysis import lens_profile as lp
from icl_geometry.lens.jlens_wrapper import state_index
from icl_geometry.plotting import apply_style, save

# Lens layers of the D-038 window, fixed on val before the test run (see DECISIONS D-038).
WINDOW: tuple[int, ...] | None = (11, 12)
QUANTITIES = ("e_Q", "e_E", "D", "r2", "fidelity")


def readout_matrix(run: str, prompt_ids: pd.Series) -> tuple[np.ndarray, list[int], dict]:
    """[n_prompts, n_layers] readout margins in the order of `prompt_ids`, the lens layers and
    the run's summary."""
    d = io.REPO_ROOT / run
    r = pd.read_parquet(d / "readout.parquet")
    wide = r.pivot(index="prompt_id", columns="layer", values="readout_margin")
    missing = int((~prompt_ids.isin(wide.index)).sum())
    if missing:
        raise SystemExit(f"{run}: {missing} prompts have no readout")
    wide = wide.loc[prompt_ids]
    if wide.isna().to_numpy().any():
        raise SystemExit(f"{run}: missing layers for some prompts")
    return wide.to_numpy(float), [int(c) for c in wide.columns], json.loads(
        (d / "summary.json").read_text())


def signals(df: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Q (frozen sequence prior's sequence part) and E (frozen evidence), signed toward the
    correct label. Needs df.llr and df.proto (for `features`)."""
    f = ro.features(df, spec)
    return np.asarray(ro.sequence_signal(f, spec), float), np.asarray(f["E"], float)


def summarise(est: dict, draws: dict, columns: list[tuple[str, int]], window) -> dict:
    """Onsets and crossover per lens (with the point crossover's bootstrap distribution and the
    half-rise layers), the output end point and the window statistics.

    Onsets: `first` = the first layer whose interval is above 0 (may be an early blip that later
    vanishes), `sustained` = the first layer from which the interval stays above 0 through the
    last lens layer. Crossover: `crossover_layer` (the D-038 claim A4) = the first layer from
    which D's interval stays above 0; `crossover_point` = the same with D's estimate in place of
    its lower bound, and `crossover_point_bootstrap` = that quantity in each draw."""
    out: dict = {}
    lo = {q: np.nanpercentile(draws[q], 2.5, axis=0) for q in ("e_Q", "e_E", "D")}
    hi = {q: np.nanpercentile(draws[q], 97.5, axis=0) for q in ("e_Q", "e_E", "D")}
    o = len(columns) - 1

    def at(layers, idx):
        return None if idx is None else layers[idx]
    for lens in ("J-lens", "logit lens"):
        cols = [i for i, (name, _) in enumerate(columns) if name == lens]
        layers = [columns[i][1] for i in cols]
        ok = np.all(np.isfinite(draws["D"]), axis=1)
        out[lens] = {
            "evidence_onset_layer": at(layers, lp.first_reliable(lo["e_E"][cols])),
            "prior_onset_layer": at(layers, lp.first_reliable(lo["e_Q"][cols])),
            "evidence_sustained_onset_layer": at(layers, lp.sustained_from(lo["e_E"][cols])),
            "prior_sustained_onset_layer": at(layers, lp.sustained_from(lo["e_Q"][cols])),
            "crossover_layer": at(layers, lp.sustained_from(lo["D"][cols])),
            "crossover_point": at(layers, lp.sustained_from(est["D"][cols])),
            "crossover_point_bootstrap": lp.layer_distribution(
                layers, [lp.sustained_from(d[cols]) for d in draws["D"][ok]]),
            "evidence_leads_layers": [layers[i] for i, c in enumerate(cols) if hi["D"][c] < 0],
        }
        for q in ("e_Q", "e_E"):
            h = lp.half_rise(est[q][cols], est[q][o])
            out[lens][f"half_rise_layer_{q}"] = {
                "estimate": None if h is None else layers[h],
                **lp.layer_distribution(layers, [lp.half_rise(d[cols], d[o])
                                                 for d in draws[q] if np.isfinite(d).all()])}
        if window:
            if not set(window) <= set(layers):
                raise SystemExit(f"window layers {window} are not all lens layers of {lens}")
            sel = [i for i, (name, layer) in enumerate(columns) if name == lens
                   and layer in window]
            for q in ("e_E", "e_Q", "D"):
                d = np.nanmean(draws[q][:, sel], axis=1)
                out[lens][f"window_mean_{q}"] = _ci(np.mean(est[q][sel]), d)
    out["output"] = {q: _ci(est[q][o], draws[q][:, o]) for q in ("e_Q", "e_E", "D")}
    if window:
        j = [i for i, (n, layer) in enumerate(columns) if n == "J-lens" and layer in window]
        g = [i for i, (n, layer) in enumerate(columns) if n == "logit lens" and layer in window]
        diff = np.nanmean(draws["e_E"][:, j], 1) - np.nanmean(draws["e_E"][:, g], 1)
        out["window_jlens_minus_logit_e_E"] = _ci(np.mean(est["e_E"][j])
                                                  - np.mean(est["e_E"][g]), diff)
    return out


def json_safe(obj):
    """NaN and infinities -> None, recursively (strict JSON)."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _ci(value: float, draws: np.ndarray) -> dict:
    d = np.asarray(draws, float)
    return {"estimate": float(value), "ci_low": float(np.nanpercentile(d, 2.5)),
            "ci_high": float(np.nanpercentile(d, 97.5)),
            "p_le_0": float(np.mean(d[np.isfinite(d)] <= 0)),
            "p_ge_0": float(np.mean(d[np.isfinite(d)] >= 0))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jlens", required=True, help="label-readout run (J-lens)")
    ap.add_argument("--logit-lens", required=True, help="label-readout run (logit lens)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true",
                    help="test split: report even if the tree is not clean (NOT FROZEN)")
    ap.add_argument("--window", default=None,
                    help="val only (design): lens layers for the window statistics, e.g. 11,12")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()

    cfgs = {k: io.RunConfig.from_yaml(io.REPO_ROOT / r / "config.yaml")
            for k, r in (("J-lens", args.jlens), ("logit lens", args.logit_lens))}
    sources = {k: c.extra["source"] for k, c in cfgs.items()}
    if len(set(sources.values())) != 1:
        raise SystemExit(f"the two readout runs read different behavior runs: {sources}")
    if bool(cfgs["J-lens"].extra.get("logit_lens")) or not cfgs["logit lens"].extra.get(
            "logit_lens"):
        raise SystemExit("--jlens must be a J-lens readout and --logit-lens a logit-lens one")
    if any(c.extra.get("limit") for c in cfgs.values()):
        raise SystemExit("readout runs with --limit are smoke runs")
    if any(c.model != args.model for c in cfgs.values()):
        raise SystemExit("the readout runs are not of --model")
    behavior = sources["J-lens"]

    frozen, problems = ro.frozen_spec_or_exit(dry_run=True)
    if args.model not in frozen["models"]:
        raise SystemExit(f"no frozen observer spec for {args.model}")
    spec = frozen["models"][args.model]
    df, _ = ro.load_runs([behavior], None)
    split = sorted(set(df.split))
    if split != ["val"]:
        if WINDOW is None:
            raise SystemExit("WINDOW is not fixed: run on val and fix it (D-038) before test")
        if problems and not args.dry_run:
            raise SystemExit("refusing a test-split run: " + "; ".join(problems)
                             + " (--dry-run reports anyway, labelled NOT FROZEN)")
    else:
        problems = []  # val is the design split: no freeze to protect (git state recorded below)
    ev = ro.Evidence(args.model, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    Q, E = signals(df, spec)

    Ys, columns, n_layers = [], [], None
    for lens, run in (("J-lens", args.jlens), ("logit lens", args.logit_lens)):
        Y, layers, summ = readout_matrix(run, df.prompt_id)
        n_layers = summ["n_layers"]
        Ys.append(Y)
        columns += [(lens, layer) for layer in layers]
    Ys.append(df.margin.to_numpy(float)[:, None])  # the model's output log-odds, last
    columns.append(("output", n_layers - 1))
    Y = np.column_stack(Ys)
    if split != ["val"]:
        if args.window:
            raise SystemExit("--window is for val; test uses the fixed WINDOW (D-038)")
        window = WINDOW
    else:
        window = tuple(int(x) for x in args.window.split(",")) if args.window else None

    rows, summary_m = [], {}
    for m in sorted(df.m.unique()):
        k = (df.m == m).to_numpy()
        codes, ta, tb, cats = lp.task_codes(df.a[k], df.b[k])
        Z, nd = lp.design_matrix(df.correct_label[k], Q[k], E[k], Y[k])
        grams = lp.task_grams(Z, codes, len(ta))
        est = lp.profile_from_gram(grams.sum(0), nd)
        draws = lp.bootstrap_profiles(grams, lp.category_weights(ta, tb, len(cats), args.n_boot,
                                                                 seed=int(m)), nd)
        for i, (lens, layer) in enumerate(columns):
            row = {"m": int(m), "lens": lens, "layer": layer, "state": state_index(layer),
                   "n": int(k.sum())}
            for q in QUANTITIES:
                row[q] = float(est[q][i])
                row[f"{q}_ci_low"] = float(np.nanpercentile(draws[q][:, i], 2.5))
                row[f"{q}_ci_high"] = float(np.nanpercentile(draws[q][:, i], 97.5))
            rows.append(row)
        summary_m[int(m)] = summarise(est, draws, columns, window) | {
            "n_prompts": int(k.sum()), "n_tasks": len(ta), "n_categories": len(cats),
            "corr_Q_E": float(np.corrcoef(Q[k], E[k])[0, 1])}
    prof = pd.DataFrame(rows)

    cfg = io.RunConfig(exp="exp1lensobserver", model=args.model, prompt_set=behavior,
                       desc=args.desc or f"lens-observer-{split[0]}", extra=vars(args))
    with io.Run(cfg) as run:
        prof.to_csv(run.path("profile.csv"), index=False)
        summary = {"exploratory": True, "decision": "D-038", "split": split,
                   "frozen": None if split == ["val"] else not problems,
                   "problems": problems, "git": io.git_state(), "behavior": behavior,
                   "readouts": {"J-lens": args.jlens, "logit lens": args.logit_lens},
                   "observer_spec": spec.get("fit_run"), "n_layers": n_layers,
                   "window": list(window) if window else None, "n_boot": args.n_boot,
                   "by_m": summary_m}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        apply_style()
        save(lens_observer({"lensobs": run.dir}), run.path("lens_observer.png"))
        lines = [f"# Where the order prior and the category evidence enter the lens readout "
                 f"({args.model}, {'+'.join(split)})", "",
                 "**EXPLORATORY (D-038).** " + ("" if not problems else "**NOT FROZEN:** "
                                                + "; ".join(problems) + ". ")
                 + "Decision position; per m and lens layer, the readout margin regressed on the "
                 "frozen observer's sequence prior Q and evidence E (one intercept per label "
                 "word); e = standardised effect; D = e_Q - e_E; 95% category-bootstrap "
                 f"intervals ({args.n_boot} draws). Lens layer l reads state l + 1; the output "
                 "row is the model's own log-odds.", "",
                 "```", json.dumps(json_safe(summary_m), indent=1), "```", ""]
        show = ["m", "lens", "layer", "state", "e_Q", "e_Q_ci_low", "e_Q_ci_high", "e_E",
                "e_E_ci_low", "e_E_ci_high", "D", "D_ci_low", "D_ci_high", "r2", "fidelity"]
        lines += [prof[show].round(3).to_markdown(index=False), "",
                  "![lens observer](lens_observer.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:8]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
