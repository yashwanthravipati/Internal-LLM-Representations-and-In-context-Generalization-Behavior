"""Method B (D-024): Sorscher's theory with a sequence prior, as a probit model of the LLM's
answer per prompt (EXPLORATORY until frozen on val; see analysis/sequence_theory.py).

    uv run python scripts/run_exp1_sequence_theory.py --behavior results/<exp1 behavior run> \
        --theory results/<Exp 1 analysis run> [--representation jspace --layer 11]

With --fit-behavior (and --fit-theory, default --theory), every model is fitted on that run
and evaluated on --behavior: the confirmatory mode (fit on val, evaluate on test; D-023 P6).
Without it, models are evaluated out of fold within --behavior.

--theory is an Exp 1 analysis run (run_exp1_analysis.py: SNR per task at its selected layer)
or a lens-geometry run (run_exp1_lens_geometry.py: SNR per task for each representation and
layer; pick one with --representation and --layer, which combines methods A and B). No model is
run.

Models (out of fold, folds = category pairs): theory (Phi(SNR), nothing fitted),
theory_alpha (SNR gain and label intercepts), order (order and labels, no geometry), and
theory + order. Reported: log-likelihood, Brier score, AUROC and answer agreement per prompt;
predicted vs observed error by m and pattern answer (calibration); task-level Spearman rho
within m and absolute error of the predicted task error; parameters of the full-data fit with
category-bootstrap CIs; the log-likelihood gain of theory + order over order alone (D-023 P6-B,
as amended 2026-11-29 after review B5: does geometry add anything once the order is known?), and
of theory + order over theory_alpha (secondary; mostly the order effect, which P2 tests). Both
gains get a category-bootstrap CI and p = (1 + #{bootstrap gains <= 0}) / (1 + n_boot).

Outputs: cv.csv, params.csv, calibration.csv, task_link.csv, prompts.parquet, summary.json,
REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_sequence_theory
from run_exp1_analysis import load_behavior

from icl_geometry import io
from icl_geometry.analysis.exp1 import _merged, category_resamples, spearman_within
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.analysis.sequence_theory import (
    MODELS,
    cv_predict,
    design_matrix,
    fit_probit,
    predict,
    scores,
)
from icl_geometry.plotting import apply_style, save

TASK = ["a", "b", "m"]


def theory_snr(path: str, split: str, representation: str | None,
               layer: int | None) -> tuple[pd.DataFrame, dict]:
    """SNR per task from an Exp 1 analysis run or a lens-geometry run."""
    d = io.REPO_ROOT / path
    tasks = pd.read_parquet(d / "tasks.parquet")
    summ = json.loads((d / "summary.json").read_text())
    tasks = tasks[tasks.split == split] if "split" in tasks else tasks
    if "representation" in tasks:
        if representation is None:
            raise SystemExit("--representation is required for a lens-geometry run")
        tasks = tasks[tasks.representation == representation]
        if layer is None:
            layer = summ["selected_layer_by_representation"][representation]
    else:
        layer = summ["selected_layer"] if layer is None else layer
    tasks = tasks[tasks.layer == layer]
    if tasks.empty:
        raise SystemExit(f"no tasks for split {split}, representation {representation}, "
                         f"layer {layer} in {path}")
    return tasks[[*TASK, "snr"]], {"theory_run": path, "representation": representation or
                                   "full", "layer": int(layer)}


def load_prompts(behavior: list[str], theory: str, representation: str | None,
                 layer: int | None, drop_missing: bool = False) -> tuple[pd.DataFrame, dict]:
    prompts, beh = load_behavior(behavior)
    df = add_order_columns(_merged(prompts[prompts.experiment == "exp1"], beh)
                           .reset_index(drop=True))
    split = df.split.unique()
    if len(split) != 1:
        raise SystemExit(f"behavior spans several splits: {split}")
    th, source = theory_snr(theory, split[0], representation, layer)
    df = df.merge(th, on=TASK, how="left", validate="many_to_one")
    missing = int(df.snr.isna().sum())
    if missing and not drop_missing:
        raise SystemExit("tasks without SNR: the theory run does not match the behavior "
                         "(--drop-missing keeps only the covered tasks, e.g. for THINGS)")
    df = df[df.snr.notna()].reset_index(drop=True)
    return df, source | {"split": split[0], "prompts_without_snr_dropped": missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--behavior", nargs="+", required=True)
    ap.add_argument("--theory", required=True, help="Exp 1 analysis or lens-geometry run")
    ap.add_argument("--fit-behavior", nargs="+", default=None,
                    help="fit on this run, evaluate on --behavior (confirmatory mode)")
    ap.add_argument("--fit-theory", default=None, help="theory run for --fit-behavior")
    ap.add_argument("--drop-missing", action="store_true",
                    help="keep only prompts whose task has an SNR (subset theories)")
    ap.add_argument("--representation", default=None)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap draws for the gains")
    ap.add_argument("--n-boot-params", type=int, default=200,
                    help="bootstrap refits for the parameter CIs")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()

    fit_df, layer = None, args.layer
    if args.fit_behavior:  # the layer comes from the fit (val) run, never from the eval run
        fit_df, fit_source = load_prompts(args.fit_behavior, args.fit_theory or args.theory,
                                          args.representation, args.layer, args.drop_missing)
        layer = fit_source["layer"]
    df, source = load_prompts(args.behavior, args.theory, args.representation, layer,
                              args.drop_missing)
    split = [source["split"]]
    if fit_df is not None:
        source |= {"fit_split": fit_source["split"], "fit_theory_run": fit_source["theory_run"]}
    labels = sorted(set(df.correct_label) | (set() if fit_df is None
                                             else set(fit_df.correct_label)))
    groups = df.pair.to_numpy()
    y = df.correct.to_numpy(float)

    desc = args.desc or f"seqtheory-{source['representation']}"
    cfg = io.RunConfig(exp="exp1seqtheory", model=df.model.iloc[0],
                       prompt_set=",".join(args.behavior), desc=desc,
                       extra=vars(args) | source)
    with io.Run(cfg) as run:
        converged, fold_failures = {}, {}
        if fit_df is None:  # out of fold: record every fold fit's convergence
            preds = {}
            for name in MODELS:
                folds: list[bool] = []
                preds[name] = cv_predict(df, name, labels, groups, args.n_folds, folds)
                fold_failures[name] = int(sum(not ok for ok in folds))
        if fit_df is not None:
            preds = {}
            for name in MODELS:
                Xf, of, _ = design_matrix(fit_df, name, labels)
                w, converged[name] = fit_probit(Xf, fit_df.correct.to_numpy(float), of,
                                                return_success=True)
                Xe, oe, _ = design_matrix(df, name, labels)
                preds[name] = predict(Xe, w, oe)
        rows = []
        for name, p in preds.items():
            row = {"model": name, **scores(y, p)}
            for m, idx in df.groupby("m").indices.items():
                row[f"loglik_m{m}"] = scores(y[idx], p[idx])["loglik"]
            rows.append(row)
        cv = pd.DataFrame(rows)
        cv.to_csv(run.path("cv.csv"), index=False)

        # per-prompt log-likelihood gains (D-023 P6-B: theory + order over order)
        ll = {k: y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))
              for k, p in preds.items()}
        resamples = list(category_resamples(df, args.n_boot))

        def gain_of(full, base):
            diff = ll[full] - ll[base]
            boots = np.array([diff[i].mean() for i in resamples])
            return {"gain": float(diff.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                         float(np.percentile(boots, 97.5))],
                    "p_le_0": float((1 + np.sum(boots <= 0)) / (1 + len(boots))),
                    "n_boot": len(boots)}

        gain = gain_of("theory + order", "order")
        gain_alpha = gain_of("theory + order", "theory_alpha")

        # parameters (fitted on the fit run if given), with category-bootstrap CIs
        prow = []
        pdf = df if fit_df is None else fit_df
        py = pdf.correct.to_numpy(float)
        boot_failures = {}
        for name in ("theory_alpha", "theory + order"):
            X, off, names = design_matrix(pdf, name, labels)
            w, ok = fit_probit(X, py, off, return_success=True)
            converged.setdefault(name, ok)
            fits = [fit_probit(X[i], py[i], off[i], return_success=True)
                    for i in category_resamples(pdf, args.n_boot_params)]
            # failed refits are dropped from the CIs (as in clustered_logit; second review)
            bw = np.array([f[0] for f in fits if f[1]]).reshape(-1, len(names))
            boot_failures[name] = int(sum(not f[1] for f in fits))
            enough = len(bw) >= 20
            for j, n in enumerate(names):
                prow.append({"model": name, "parameter": n, "estimate": float(w[j]),
                             "ci_low": float(np.percentile(bw[:, j], 2.5)) if enough
                             else float("nan"),
                             "ci_high": float(np.percentile(bw[:, j], 97.5)) if enough
                             else float("nan")})
        params = pd.DataFrame(prow)
        params.to_csv(run.path("params.csv"), index=False)

        # calibration: observed vs predicted error by m and pattern answer
        cal = df[["m", "pattern_answer"]].assign(observed_error=1 - y)
        for k, p in preds.items():
            cal[f"predicted_error_{k}"] = 1 - p
        cal = cal.groupby(["m", "pattern_answer"]).agg(
            n=("observed_error", "size"), **{c: (c, "mean") for c in cal.columns
                                             if c.endswith("error") or "predicted" in c}
        ).reset_index()
        cal.to_csv(run.path("calibration.csv"), index=False)

        # task level: rho within m and absolute error of the predicted task error
        t = df[[*TASK, "soft_error", "error"]].copy()
        for k, p in preds.items():
            t[f"pred_{k}"] = 1 - p
        t = t.groupby(TASK).mean().reset_index()
        link = pd.DataFrame([{"model": k,
                              "rho_within_m_soft_error": spearman_within(t, f"pred_{k}",
                                                                         "soft_error"),
                              "mae_error": float(np.mean(np.abs(t[f"pred_{k}"] - t.error)))}
                             for k in preds])
        link.to_csv(run.path("task_link.csv"), index=False)
        io.write_parquet(df[["prompt_id", *TASK, "pattern_answer", "correct"]].assign(
            **{f"p_{k}": p for k, p in preds.items()}), run.path("prompts.parquet"))

        summary = {"exploratory": fit_df is None, **source, "labels": labels,
                   "n_prompts": len(df), "cv": cv.set_index("model").to_dict("index"),
                   "loglik_gain_theory_over_order": gain,
                   "loglik_gain_order_over_theory_alpha": gain_alpha,
                   "converged": converged, "param_bootstrap_failures": boot_failures,
                   "cv_fold_failures": fold_failures,
                   "task_link": link.set_index("model").to_dict("index")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_sequence_theory({"seqtheory": run.dir}), run.path("exp1_sequence_theory.png"))

        lines = [
            f"# Experiment 1: Sorscher theory with a sequence prior ({cfg.model})", "",
            "**EXPLORATORY (D-024, method B).** P(correct) = Phi(alpha SNR + order terms + label "
            f"intercepts). Behavior: {', '.join(f'`{b}`' for b in args.behavior)} "
            f"({split[0]}, {len(df)} prompts). SNR: `{args.theory}`, representation "
            f"{source['representation']}, layer {source['layer']}.", "",
            ("## Out-of-fold prediction of the LLM's answers (folds = category pairs)"
             if fit_df is None else
             f"## Prediction of the LLM's answers (fitted on {source['fit_split']}, "
             f"evaluated on {split[0]})"), "",
            cv.round(4).to_markdown(index=False), "",
            f"Log-likelihood gain per prompt, theory + order over order alone (D-023 P6-B): "
            f"{gain['gain']:+.4f} [{gain['ci95'][0]:+.4f}, {gain['ci95'][1]:+.4f}], p = "
            f"{gain['p_le_0']:.4f}. Theory + order over theory_alpha (secondary): "
            f"{gain_alpha['gain']:+.4f} [{gain_alpha['ci95'][0]:+.4f}, "
            f"{gain_alpha['ci95'][1]:+.4f}].", "",
            f"Converged (largest gradient below 1e-6 per prompt): {converged}; failed "
            f"parameter-bootstrap refits, dropped from the CIs: {boot_failures}"
            + (f"; failed fold fits: {fold_failures}" if fold_failures else "") + ".", "",
            "## Parameters (full-data fit, category-bootstrap 95% CI)", "",
            params.round(3).to_markdown(index=False), "",
            "## Calibration: observed vs predicted error", "",
            cal.round(3).to_markdown(index=False), "",
            "## Task level", "", link.round(3).to_markdown(index=False), "",
            "![calibration](exp1_sequence_theory.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:14]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
