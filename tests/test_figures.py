"""scripts/make_figures.py renders every figure from synthetic run directories with the same
files and columns the analysis scripts write (no model, no real results needed)."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from icl_geometry import io

spec = importlib.util.spec_from_file_location("make_figures",
                                              io.REPO_ROOT / "scripts" / "make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

MODEL = "Qwen/Qwen3.5-0.8B"
N_STATES = 25


def _run(root, name, extra=None):
    d = root / name
    d.mkdir()
    cfg = io.RunConfig(exp=name, model=MODEL, prompt_set="p", extra=extra or {})
    (d / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
    (d / "metadata.json").write_text(json.dumps({"run_id": name, "git": {"commit": "abc"},
                                                 "status": "ok"}))
    return d


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(0)
    out = {}

    d = _run(root, "exp1", {"eval_split": "test", "select_split": "val"})
    layers = np.arange(N_STATES)
    pd.DataFrame([{"layer": int(l_), "split": s, "rho_within_m": rng.uniform(),
                   "rho_pooled": rng.uniform(), "rho_signal_within_m": rng.uniform(),
                   "rho_proto_within_m": rng.uniform() if s == "test" else np.nan,
                   "rho_theory_vs_proto_within_m": rng.uniform() if s == "test" else np.nan}
                  for s in ("val", "test") for l_ in layers]).to_csv(d / "layer_profile.csv",
                                                                       index=False)
    tasks = pd.DataFrame([{"a": f"c{i}", "b": f"c{j}", "m": m, "layer": int(l_), "split": s,
                           "theory_error": rng.uniform(0, 0.5), "soft_error": rng.uniform(0, 0.5),
                           "error": rng.uniform(0, 0.5), "proto_error": rng.uniform(0, 0.5),
                           "signal": rng.uniform()}
                          for i in range(4) for j in range(4) if i != j for m in (1, 2, 4, 8)
                          for l_ in (3, 4) for s in ("val", "test")])
    tasks.to_parquet(d / "tasks.parquet")
    pd.DataFrame([{"m": m, "measure": c, "mean": rng.uniform(0, 0.5), "ci_low": 0.0,
                   "ci_high": 0.5, "n_tasks": 12}
                  for m in (1, 2, 4, 8) for c in ("error", "soft_error", "theory_error",
                                                  "theory_error_gain", "proto_error")]
                 ).to_csv(d / "learning_curves.csv", index=False)
    (d / "summary.json").write_text(json.dumps({
        "selected_layer": 4, "n_layers_states": N_STATES, "rho": 0.4, "ci95": [0.1, 0.6],
        "null_95pct": 0.2, "rho_by_m": {"1": 0.1, "2": 0.3, "4": 0.4, "8": 0.5},
        "noise_ceiling": {"rho_ceiling": 0.7}, "absolute_agreement": {"snr_gain_alpha": 1.5},
        "error_measure": "soft_error", "calib_error_measure": "error"}))
    out["exp1"] = d

    d = _run(root, "t022")
    pd.DataFrame([{"kind": k, "m": m, "theory_full": rng.uniform(), "mc_error": rng.uniform()}
                  for k in ("high_d", "low_d") for m in (1, 2) for _ in range(5)]
                 ).to_parquet(d / "theory_vs_mc.parquet")
    out["t022"] = d

    d = _run(root, "t023")
    pd.DataFrame([{"layer": l_, "m": m, "theory_error": rng.uniform(0, 0.5),
                   "proto_error": rng.uniform(0, 0.5)}
                  for l_ in (0, 12, 24) for m in (1, 4) for _ in range(5)]
                 ).to_parquet(d / "theory_vs_mc.parquet")
    out["t023"] = d

    d = _run(root, "h2")
    h2 = pd.DataFrame([{"position": p, "layer": l_, "depth": 100 * l_ / (N_STATES - 1),
                        "domain": "animals", "cued_attr": c, "m": 4,
                        **{k: rng.normal() for k in ("delta_snr_cued", "delta_snr_uncued",
                                                     "delta_acc_cued", "delta_acc_uncued")}}
                       for p in ("query_item", "decision") for l_ in (0, 8, 16, 24)
                       for c in ("class", "habitat")])
    h2.to_parquet(d / "h2_metrics.parquet")
    pd.DataFrame([{"domain": "animals", "cued_attr": c, "m": 4, "condition": cond,
                   "congruent": cg, "accuracy": rng.uniform(0.4, 0.9), "n": 64}
                  for c in ("class", "habitat") for cond in ("main", "random_label")
                  for cg in (False, True)]).to_csv(d / "behavior_by_group.csv", index=False)
    out["h2"] = d

    d = _run(root, "prompt")
    pd.DataFrame([{"layer": int(l_)} | {f"rho_within_{k}_{c}": rng.uniform(-0.1, 0.3)
                                         for k in ("m", "task")
                                         for c in ("proto_margin", "exemplar_margin",
                                                   "centroid_margin")}
                  for l_ in layers]).to_csv(d / "layer_profile.csv", index=False)
    (d / "summary.json").write_text(json.dumps({
        "selected_layer": 10, "n_layers_states": N_STATES, "null_95pct_within_m": 0.02,
        "null_95pct_within_task": 0.03}))
    out["prompt"] = d

    d = _run(root, "order")
    cells = [("alternating", "continues"), ("alternating", "breaks"), ("blocked", "continues"),
             ("blocked", "breaks"), ("other", "none")]
    pd.DataFrame([{"m": m, "pattern": p, "pattern_answer": a, "accuracy": rng.uniform(0.3, 1),
                   "n": 50, "ci_low": 0.2, "ci_high": 1.0}
                  for m in (2, 4) for p, a in cells]).to_csv(d / "order_effects.csv",
                                                              index=False)
    pd.DataFrame([{"m": m, "pattern_answer": "all", "llm_accuracy": 0.6,
                   "prototype_accuracy": 0.95, "theory_accuracy": 0.9, "n": 100}
                  for m in (2, 4)]).to_csv(d / "gap.csv", index=False)
    pd.DataFrame([{"measure": k, "rho": 0.3, "ci_low": 0.2, "ci_high": 0.4, "null_95pct": 0.05,
                   "rho_ceiling": 0.7} for k in ("raw", "order-adjusted")]
                 ).to_csv(d / "theory_link.csv", index=False)
    out["order"] = d

    learners = ["prototype", "exemplar", "gcm_1"]
    d = _run(root, "incontext")
    pd.DataFrame([{"state": s, "depth": 100 * s / (N_STATES - 1),
                   "r2_geometry": rng.uniform(0, 0.1), "r2_order_geometry": rng.uniform(0.5, 0.7),
                   **{f"rho_within_m_{c}": rng.uniform(0, 0.3) for c in learners}}
                  for s in range(0, N_STATES, 4)]).to_csv(d / "layer_profile.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"learners": learners, "r2_order": 0.58,
                                                "r2_base": 0.23}))
    out["incontext"] = d

    d = _run(root, "align")
    pd.DataFrame([{"position": p, "state": s, "depth": 100 * s / (N_STATES - 1), "stratum": st,
                   "n": 50, "decoder_accuracy": rng.uniform(0.4, 1), "llm_accuracy": 0.6}
                  for p in ("query_item", "decision") for s in range(0, N_STATES, 4)
                  for st in ("all", "m=2 breaks", "m=2 continues", "m=2 none")]
                 ).to_csv(d / "profile.csv", index=False)
    out["align"] = d
    d = _run(root, "align_fixed")  # a test run: one state per position, fixed on val
    pd.DataFrame([{"position": p, "state": s, "depth": 100 * s / (N_STATES - 1), "stratum": st,
                   "n": 50, "decoder_accuracy": 0.88, "llm_accuracy": 0.62}
                  for p, s in (("query_item", 16), ("decision", 20))
                  for st in ("all", "m=2 breaks", "m=2 continues", "m=2 none")]
                 ).to_csv(d / "profile.csv", index=False)
    out["align_fixed"] = d

    d = _run(root, "ctxgeom")
    pd.DataFrame([{"condition": c, "attribute": a, "state": s, "depth": 100 * s / (N_STATES - 1),
                   "signal_diff": rng.normal(), "signal_diff_ci_low": -1, "signal_diff_ci_high": 1,
                   "loo_accuracy_context": rng.uniform(0.5, 1), "loo_accuracy_nodemo": 0.7}
                  for c in ("main", "random_label") for a in ("cued", "uncued")
                  for s in range(0, N_STATES, 4)]).to_csv(d / "profile.csv", index=False)
    out["ctxgeom"] = d

    d = _run(root, "labels")
    pd.DataFrame([{"m": m, "pattern_answer": pa, "layer": l_, "state": l_ + 1,
                   "mean_margin": rng.normal(), "correct_leads": rng.uniform()}
                  for m in (2, 4) for pa in ("continues", "breaks", "none")
                  for l_ in range(0, N_STATES - 2, 3)]).to_csv(d / "profile.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"n_layers": N_STATES - 1, "lens": "J-lens"}))
    out["labels"] = d

    d = _run(root, "seqtheory")
    pd.DataFrame([{"m": m, "pattern_answer": pa, "n": 40, "observed_error": rng.uniform(0, 0.7),
                   **{f"predicted_error_{k}": rng.uniform(0, 0.7)
                      for k in ("theory", "theory_alpha", "order", "theory + order")}}
                  for m in (2, 4) for pa in ("breaks", "continues", "none")]
                 ).to_csv(d / "calibration.csv", index=False)
    out["seqtheory"] = d

    d = _run(root, "lensgeom")
    reps = ["full", "jspace", "jspace_logit", "concepts", "concepts_logit", "pca_30",
            "random_30_0"]
    pd.DataFrame([{"representation": r, "layer": l_, "dim": 30,
                   "rho_within_m": rng.uniform(0, 0.4), "r2_order_geometry": rng.uniform(0.5, 0.7)}
                  for r in reps for l_ in (8, 11, 13)]).to_csv(d / "comparison.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"noise_ceiling": {"rho_ceiling": 0.7}}))
    out["lensgeom"] = d

    for design in ("exp2", "exp1-order"):
        d = _run(root, f"patching_{design}")
        if design == "exp2":
            conds = [("item <- shuffled", "query_item", 5, 14), ("decision <- other cue",
                                                                  "decision", 15, 19)]
        else:
            conds = [(f"{p} state {s}", p, s, s) for p in ("decision", "query_item")
                     for s in range(1, N_STATES)]
        pd.DataFrame([{"condition": c, "position": p, "states": f"{a}-{b}", "state": a, "n": 30,
                       "accuracy": rng.uniform(0, 1), "ci_low": 0.0, "ci_high": 1.0,
                       "target_accuracy": 0.05, "source_accuracy": 0.6, "change": 0.1,
                       "recovery": 0.2, "follows_source": rng.uniform(0, 1)}
                      for c, p, a, b in conds]).to_csv(d / "summary.csv", index=False)
        (d / "summary.json").write_text(json.dumps({"design": design, "target_accuracy": 0.3,
                                                    "n_layers": N_STATES - 1}))
        out["patching" if design == "exp2" else "patching_exp1"] = d

    d = _run(root, "human")
    pd.DataFrame([{"representation": "llm", "layer": l_, "dim": 32,
                   "rho_within_m": rng.uniform(0, 0.4)} for l_ in range(N_STATES)] +
                 [{"representation": "human", "layer": -1, "dim": 66, "rho_within_m": 0.3}]
                 ).to_csv(d / "comparison.csv", index=False)
    pd.DataFrame({"layer": range(N_STATES), "rsa_spearman": rng.uniform(0, 0.5, N_STATES)}
                 ).to_csv(d / "rsa.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"rho_human": 0.3, "ci_human": [0.2, 0.4],
                                                "noise_ceiling": {"rho_ceiling": 0.7}}))
    out["human"] = d

    d = _run(root, "logitmodel")
    g = pd.DataFrame([{"term": t, "model": mdl, "estimate": rng.normal()}
                      for mdl in ("with geometry", "order only")
                      for t in ("Intercept", "snr_z", "alt_continues", "alt_breaks")
                      if not (mdl == "order only" and t == "snr_z")])
    g.assign(boot_ci_low=g.estimate - 0.2, boot_ci_high=g.estimate + 0.2).to_csv(
        d / "coefficients.csv", index=False)
    out["logitmodel"] = d

    d = _run(root, "h3")
    pd.DataFrame([{"predictors": p, "metric": "auroc", "value": 0.6, "ci_low": 0.5,
                   "ci_high": 0.7, "n_fit": 10, "n_eval": 10}
                  for p in ("baseline (label bias + m)",
                            "neutral geometry (selected layer + layer 0)",
                            "full baseline (+ neutral geometry, frequency, tokens)",
                            "shift score", "full baseline + shift",
                            "CIRCULAR: last-layer decision projection")]
                 ).to_csv(d / "h3_results.csv", index=False)
    pd.DataFrame({"layer": layers, "val_auroc_shift": rng.uniform(0.4, 0.7, N_STATES)}
                 ).to_csv(d / "layer_profile_val.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"selected_layer": 10, "incremental_shift": {
        "gain": 0.05, "ci_low": -0.01, "ci_high": 0.1}}))
    out["h3"] = d

    for name in ("jlens", "logit"):
        d = _run(root, name)
        pd.DataFrame([{"position": p, "layer": l_, "condition": c,
                       "rule_readout": rng.normal()}
                      for p in ("query_item", "decision") for l_ in (0, 11, 23)
                      for c in ("random_label", "main", "explicit_rule")]
                     ).to_parquet(d / "readout.parquet")
        out[name] = d

    d = _run(root, "h5")
    reps = ["full", "jspace", "attr_span", "logit_span", "pca_r", "random_r_0", "random_r_1"]
    pd.DataFrame([{"predictors": r, "metric": "auroc", "value": rng.uniform(0.4, 0.7),
                   "ci_low": 0.3, "ci_high": 0.8, "n_fit": 5, "n_eval": 5, "layer": l_}
                  for l_ in (8, 11) for r in reps]).to_csv(d / "h5_auroc.csv", index=False)
    out["h5"] = d

    d = _run(root, "patchanalysis")
    pd.DataFrame([{"position": p, "state": s, "recovery": rng.uniform(-0.1, 1),
                   "recovery_ci_low": -0.2, "recovery_ci_high": 1.0}
                  for p in ("decision", "query_item") for s in range(1, N_STATES)]
                 ).to_csv(d / "exp1_states.csv", index=False)
    pd.DataFrame([{"condition": c, "change": v, "change_ci_low": v - 0.05,
                   "change_ci_high": v + 0.05, "follows_shift": 0.2, "follows_shift_ci_low": 0.1,
                   "follows_shift_ci_high": 0.3}
                  for c, v in (("item <- shuffled", 0.0), ("item <- other cue", 0.01),
                               ("decision <- shuffled", -0.04), ("decision <- other cue", -0.16))]
                 ).to_csv(d / "exp2_conditions.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"n_layers": N_STATES - 1, "splits": ["val"],
                                                "exp1": {"late_from": 20}}))
    out["patchanalysis"] = d

    d = _run(root, "gap")
    pd.DataFrame([{"m": m, "pattern_answer": pa, "llm_error": e, "llm_error_ci_low": e - 0.02,
                   "llm_error_ci_high": e + 0.02, "prototype_error": 0.05,
                   "theory_error": 0.08, "decoder_error_decision": 0.1,
                   "share_of_gap": 0.3 if pa != "all" else 1.0}
                  for m, pa, e in ((2, "continues", 0.13), (2, "breaks", 0.67), (2, "none", 0.38),
                                   (2, "all", 0.39), (4, "none", 0.12), (4, "all", 0.12))]
                 ).to_csv(d / "gap.csv", index=False)
    out["gap"] = d

    d = _run(root, "confirmatory")
    pd.DataFrame([{"test": f"P{k}", "claim": "c", "estimate": e, "ci_low": e - 0.1,
                   "ci_high": e + 0.1, "ci_level": 0.9 if k == 4 else 0.95, "p": 0.01,
                   "source": "s", "p_holm": 0.03, "reject_h0": k != 5}
                  for k, e in zip(range(1, 7), (0.38, 0.55, 0.013, -0.0015, 0.0009, 0.012),
                                  strict=True)]).to_csv(d / "family.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"frozen": {"h2": {"delta": 0.0084}}}))
    out["confirmatory"] = d

    d = _run(root, "promptpred")
    pd.DataFrame([{"model": mdl, "loglik": ll}
                  for mdl, ll in (("order", -0.40), ("theory + order", -0.399),
                                  ("neutral_prototype", -0.47),
                                  ("neutral_prototype + order", -0.395),
                                  ("P6 model (theory + order, no m term)", -0.42),
                                  ("theory", -0.85))]).to_csv(d / "test_scores.csv", index=False)
    pd.DataFrame([{"m": m, "pattern_answer": pa, "n": 10, "observed_error": e,
                   "predicted_error_order": e, "predicted_error_theory + order": e,
                   "predicted_error_theory": 0.08,
                   "predicted_error_neutral_prototype + order": e}
                  for m, pa, e in ((2, "breaks", 0.67), (2, "continues", 0.13), (2, "none", 0.38),
                                   (4, "none", 0.12))]).to_csv(d / "calibration.csv", index=False)
    out["promptpred"] = d

    d = _run(root, "steer_select", {"mode": "select"})
    pd.DataFrame([{"state": st, "order_effect": 0.5 - 0.03 * (st - 12),
                   "order_effect_matched": 0.52, "projection_var": 4.0, "matched_var": 4.0}
                  for st in range(12, 20)]).to_csv(d / "selection.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"selected_state": 17,
                                                "unablated_order_effect": 0.54}))
    out["steer_select"] = d
    d = _run(root, "steer_test", {"mode": "test"})
    pd.DataFrame([{"condition": c, "n": 100, "accuracy": a, "order_effect": oe,
                   "accuracy_continues": a + oe / 2, "accuracy_breaks": a - oe / 2,
                   "accuracy_none": a}
                  for c, a, oe in (("unablated", 0.61, 0.54), ("ablated", 0.65, 0.2),
                                   ("matched_0", 0.6, 0.52), ("matched_1", 0.61, 0.5),
                                   ("random_0", 0.61, 0.54), ("category", 0.5, 0.5))]
                 ).to_csv(d / "conditions.csv", index=False)
    pd.DataFrame([{"metric": mt, "ablated_minus_matched": e, "n": 100, "ci_low": e - 0.05,
                   "ci_high": e + 0.05}
                  for mt, e in (("order_effect", -0.3), ("accuracy_breaks", 0.2),
                                ("accuracy_continues", -0.1), ("accuracy_none", 0.0),
                                ("accuracy", 0.03))]
                 ).to_csv(d / "beyond_matched.csv", index=False)
    pd.DataFrame([{"condition": c, "n_tasks": 30, "gap": g}
                  for c, g in (("unablated", 0.31), ("ablated", 0.25))]
                 ).to_csv(d / "theory_link.csv", index=False)
    out["steer_test"] = d

    d = _run(root, "priorchecks")
    pd.DataFrame({"ctx": [f"c{i}" for i in range(30)], "cf_first": rng.normal(0, 1, 30),
                  "bc_first": rng.normal(0, 1, 30), "n": 13}).to_csv(d / "batch_prior.csv",
                                                                       index=False)
    (d / "summary.json").write_text(json.dumps({"batch": {
        "bc_on_cf_slope": 0.8, "bc_on_cf_intercept": 0.1, "bc_cf_r2": 0.6, "mean_acc_raw": 0.6,
        "mean_acc_cc": 0.62, "mean_acc_bc_loo": 0.7, "mean_acc_oracle": 0.85,
        "mean_auroc": 0.88}}))
    pd.DataFrame({"seq": ["FFSS", "FSFS", "FSSF", "SFFS", "SFSF", "SSFF"],
                  "cf_first": [0.5, 1.0, -0.2, 0.2, -1.0, -0.5]}).to_csv(d / "order_prior.csv",
                                                                         index=False)
    pd.DataFrame([{"m": m, "pattern_answer": pa, "llm": 0.6, "theory": 0.9,
                   "prototype_neutral": 0.95, "prototype_incontext": 0.87,
                   "decoder_query_item": 0.88}
                  for m, pa in ((2, "breaks"), (2, "continues"), (2, "none"), (4, "none"))]
                 ).to_csv(d / "comparator.csv", index=False)
    out["priorchecks"] = d

    models = ["bayesian", "simple", "switching", "ideal", "order", "theory + order",
              "prototype + order", "measured prior + order"]
    params = (["w_trans_m2", "w_trans_m4", "w_label_m2", "w_label_m4", "w_evidence_m2",
               "w_evidence_m4"] + [f"prior_to_evidence_sd_m{m}" for m in (2, 4)]
              + [f"evidence_weight_m{m}" for m in (2, 4)])
    cal_cols = {"n": 1000, "raw": 0.71, "content_free": 0.71, "sequence_predicted_bias": 0.75,
                "batch_plain": 0.81, "batch_by_label": 0.83, "best_threshold": 0.91}
    for name in ("observer_fit", "observer_fit_b"):
        d = _run(root, name, {"mode": "fit"})
        pd.DataFrame({"model": models, "val_oof_loglik": -0.41 + rng.normal(0, 0.01, 8)}
                     ).assign(gain_over_order=lambda t: t.val_oof_loglik - t.val_oof_loglik[4]
                              ).to_csv(d / "observers_val.csv", index=False)
        est = rng.uniform(0.1, 5, len(params))
        pd.DataFrame({"parameter": params, "estimate": est, "ci_low": est * 0.8,
                      "ci_high": est * 1.2}).to_csv(d / "weights.csv", index=False)
        pd.DataFrame([{"data": "fixed context (val, out of fold over pairs)", **cal_cols},
                      {"data": "main (val)", "n": 500, "raw": 0.7, "content_free": 0.72}]
                     ).to_csv(d / "calibration.csv", index=False)
        out[name] = d
    d = _run(root, "observer_test", {"mode": "test"})
    pd.DataFrame([{"full": a, "base": "order", "gain": g, "ci_low": g - 0.01,
                   "ci_high": g + 0.01, "gain_m2": g, "gain_m4": g}
                  for a, g in zip([m for m in models if m != "order"],
                                  rng.normal(0, 0.02, 7), strict=True)]
                 + [{"full": "bayesian", "base": "switching", "gain": 0.05, "ci_low": 0.04,
                     "ci_high": 0.06, "gain_m2": 0.05, "gain_m4": 0.05}]
                 ).to_csv(d / "test_gains.csv", index=False)
    pd.DataFrame([{"data": "fixed context", **cal_cols},
                  {"data": "main (test)", "n": 500, "raw": 0.7, "content_free": 0.72}]
                 ).to_csv(d / "calibration.csv", index=False)
    pd.DataFrame([{"comparison": c, "rho_within_m": r, "ci_low": r - 0.1, "ci_high": r + 0.1,
                   "rho_m2": r, "rho_m4": r}
                  for c, r in (("pair: theory error vs model soft error", 0.4),
                               ("pair: theory sensitivity vs model d'", 0.35),
                               ("task: theory error vs model soft error (raw)", 0.39))]
                 ).to_csv(d / "sdt_summary.csv", index=False)
    pd.DataFrame([{"position": pos, "state": 12, "prompts": pr, "n": 100, "auroc_model": 0.7,
                   "auroc_decoder": 0.9, "dprime_model": 0.7, "dprime_decoder": 1.8,
                   "readout_efficiency": e}
                  for pos in ("query_item", "decision")
                  for pr, e in (("m = 2, all", 0.3), ("m = 4, all", 0.8),
                                ("m = 2, no simple pattern", 0.25))]
                 ).to_csv(d / "readout_efficiency.csv", index=False)
    seqs2 = ["FFSS", "FSFS", "FSSF", "SFFS", "SFSF", "SSFF"]
    pd.DataFrame([{"m": m, "seq": sq, "n": 50, "predicted_prior": rng.normal(),
                   "measured_prior": rng.normal(), "model_logodds": rng.normal(),
                   "accuracy": 0.7}
                  for m, seqs in ((2, seqs2), (4, [x + x for x in seqs2]))
                  for sq in seqs]).to_csv(d / "orders.csv", index=False)
    out["observer_test"] = d
    d = _run(root, "observer_new", {"mode": "test-new"})
    pd.DataFrame({"m": 4, "seq": [f"s{i}" for i in range(70)], "n": 240,
                  "predicted_prior_first": rng.normal(0, 1, 70),
                  "predicted_accuracy": rng.uniform(0.6, 0.9, 70), "n_obs": 240,
                  "measured_prior": rng.normal(0, 1, 70), "model_logodds": rng.normal(0, 1, 70),
                  "accuracy": rng.uniform(0.6, 0.9, 70)}).to_csv(d / "orders.csv", index=False)
    out["observer_new"] = d
    d = _run(root, "lensobs")
    rows = []
    for m in (2, 4):
        for lens, layers in (("J-lens", range(23)), ("logit lens", range(23)), ("output", [23])):
            for layer in layers:
                row = {"m": m, "lens": lens, "layer": layer, "state": layer + 1, "n": 100}
                for q in ("e_Q", "e_E", "D", "r2", "fidelity"):
                    v = float(rng.normal(0.1, 0.05))
                    row |= {q: v, f"{q}_ci_low": v - 0.02, f"{q}_ci_high": v + 0.02}
                rows.append(row)
    pd.DataFrame(rows).to_csv(d / "profile.csv", index=False)
    (d / "summary.json").write_text(json.dumps({
        "n_layers": 24, "split": ["val"], "window": [11, 12],
        "by_m": {"2": {"J-lens": {"crossover_layer": 14}},
                 "4": {"J-lens": {"crossover_layer": None}}}}))
    out["lensobs"] = d
    d = _run(root, "ordersize")
    pd.DataFrame({"seq": [f"s{i}" for i in range(70)], "model_logodds": rng.normal(0, 1, 70),
                  "bias_dbm_loo": rng.normal(0, 1, 70), "bias_na_prior_loo": rng.normal(0, 1, 70),
                  "accuracy": rng.uniform(0.5, 1, 70), "acc_frozen": rng.uniform(0.85, 0.9, 70),
                  "acc_prior weight": rng.uniform(0.5, 1, 70)}).to_csv(d / "orders.csv",
                                                                       index=False)
    (d / "summary.json").write_text(json.dumps({"primary": "prior weight", "n_orders": 70}))
    out["ordersize"] = d
    d = _run(root, "orderchoice")
    pd.DataFrame({"seq": [f"s{i}" for i in range(70)], "predicted_lean": rng.normal(0, 1, 70),
                  "accuracy": rng.uniform(0.5, 1, 70),
                  "choice": ["neutral"] * 10 + ["biased"] * 10 + [""] * 50}).to_csv(
        d / "orders.csv", index=False)
    pd.DataFrame({"rule": ["all 70 orders", "10 most neutral orders", "evidence-aligned order"],
                  "accuracy": [0.87, 0.91, 0.98], "ci_low": [0.82, 0.85, 0.96],
                  "ci_high": [0.92, 0.96, 1.0], "n_prompts": [16800, 2400, 240]}).to_csv(
        d / "strategies.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"observer": "v1",
                                                "observer_guess_accuracy": 0.98}))
    out["orderchoice"] = d
    d = _run(root, "observerv2")
    pd.DataFrame({"seq": [f"s{i}" for i in range(70)], "accuracy": rng.uniform(0.5, 1, 70),
                  "predicted_accuracy_v1": rng.uniform(0.85, 0.9, 70),
                  "predicted_accuracy_v2": rng.uniform(0.6, 0.95, 70),
                  "predicted_bias_v2": rng.normal(0, 1, 70),
                  "model_logodds": rng.normal(0, 1, 70)}).to_csv(d / "orders.csv", index=False)
    (d / "summary.json").write_text(json.dumps({"criteria": {"C3": {"mae_v2": 0.3,
                                                                    "mae_constant": 0.47}}}))
    out["observerv2"] = d
    d = _run(root, "dbm")
    pd.DataFrame([{"fit": f, "parameter": p_, "alpha": a, "r2_max_over_other": 0.1 + a * k}
                  for k, f in enumerate(["x", "y"]) for p_ in ("alpha_t", "alpha_l")
                  for a in (0.02, 0.5, 1.0)]).to_csv(d / "profiles.csv", index=False)
    pd.DataFrame({"fit": ["x", "y"], "alpha_t": [1.0, 0.9], "alpha_t_ci": ["[0.98, 1.0]",
                                                                         "[0.8, 0.94]"],
                  "alpha_l": [0.02, 0.98], "alpha_l_ci": ["[0.02, 0.02]", "[0.9, 0.98]"]}).to_csv(
        d / "fits.csv", index=False)
    pd.DataFrame({"parameter": ["alpha_t"], "value": [0.77], "label": ["humans"]}).to_csv(
        d / "human_values.csv", index=False)
    out["dbm"] = d
    names = ([f"L{i}.linear{h}" for i in range(4) for h in range(3)]
             + [f"L{i}.mlp" for i in range(4)])
    d = _run(root, "ablation_select", {"mode": "select"})
    pd.DataFrame({"name": names, "kind": ["linear"] * 12 + ["mlp"] * 4,
                  "order_push": rng.normal(0, 0.1, 16), "evidence": rng.normal(0, 0.1, 16),
                  "write_size": rng.uniform(0.1, 1, 16)}).to_csv(d / "components.csv",
                                                               index=False)
    pd.DataFrame({"k": [1, 2, 4], "order_effect": [0.5, 0.4, 0.3],
                  "order_effect_matched": [0.55, 0.55, 0.54], "accuracy": [0.61, 0.63, 0.64],
                  "accuracy_matched": [0.61, 0.61, 0.6]}).to_csv(d / "selection.csv",
                                                                 index=False)
    (d / "summary.json").write_text(json.dumps({"n_components": 16, "selected_k": 2}))
    out["ablation_select"] = d
    d = _run(root, "ablation_test", {"mode": "test", "selected_components": names[:2],
                                     "extra_sets": {"evidence8": names[-2:],
                                                    "suppress8": names[2:4]}})
    n = 300
    pr = pd.DataFrame({"pattern_answer": rng.choice(["continues", "breaks", "none"], n),
                       "margin_unablated": rng.normal(0.3, 1, n),
                       "margin_ablated": rng.normal(0.4, 1, n)})
    for c in ("margin_matched_0", "margin_matched_1", "margin_evidence8", "margin_suppress8"):
        pr[c] = np.where(np.arange(n) < 120, rng.normal(0.3, 1, n), np.nan)
    pr.to_parquet(d / "prompts.parquet")
    out["ablation_test"] = d
    d = _run(root, "ablation_obs")
    conds = ["unablated", "abl", "matched_0", "top4", "pure8", "evidence", "suppress8",
             "mlp12_17", "ref_na_calibrated"]
    rq, re_ = rng.uniform(0.2, 2, len(conds)), rng.uniform(0.2, 3, len(conds))
    rq[0] = re_[0] = 1
    pd.DataFrame({"condition": conds, "rho_Q": rq, "rho_Q_ci_low": rq - 0.1,
                  "rho_Q_ci_high": rq + 0.1, "rho_E": re_, "rho_E_ci_low": re_ - 0.2,
                  "rho_E_ci_high": re_ + 0.2}).to_csv(d / "profiles_subset.csv", index=False)
    out["ablation_obs"] = d
    return out


RUN_KEYS = {"exp1_rho_by_layer": ["exp1"], "exp1_scatter": ["exp1"],
            "exp1_learning_curves": ["exp1"], "theory_vs_prototype_synthetic": ["t022"],
            "exp1_prompt_level": ["prompt"], "exp1_order": ["order"],
            "exp1_incontext": ["incontext"], "readout_alignment": ["align"],
            "context_geometry": ["ctxgeom"], "exp1_label_readout": ["labels"],
            "exp1_sequence_theory": ["seqtheory"], "exp1_lens_geometry": ["lensgeom"],
            "patching": ["patching"], "exp1_human_geometry": ["human"],
            "exp1_logit": ["logitmodel"],
            "theory_vs_prototype_neutral": ["t023"], "h2_profile": ["h2"],
            "h2_by_cue": ["h2"],
            "h3_auroc": ["h3"], "h4_readout": ["jlens", "logit"], "h5_auroc": ["h5"],
            "patching_summary": ["patchanalysis"], "exp1_gap": ["gap"],
            "exp1_layer_story": ["align", "labels", "patchanalysis"],
            "confirmatory_summary": ["confirmatory"],
            "exp1_prompt_predictor": ["promptpred"], "steering": ["select", "test"],
            "readout_bottleneck": ["align", "align_test", "gap"],
            "prior_checks": ["priorchecks"],
            "observer_summary": ["observer_fit", "observer_test", "observer_fit_b",
                                 "observer_test_fixedctx"],
            "observer_orders": ["observer_test", "observer_new"],
            "lens_observer": ["lensobs"], "order_size": ["ordersize"],
            "order_choice": ["orderchoice"], "observer_v2": ["observerv2"],
            "dbm_params": ["dbm"],
            "ablation": ["ablation_select", "ablation_test", "ablation_obs"]}


def test_every_figure_function_is_covered():
    assert set(RUN_KEYS) == set(mf.FIGURES)


@pytest.mark.parametrize("name", sorted(RUN_KEYS))
def test_figure_renders(name, runs, tmp_path):
    keys = {"select": "steer_select", "test": "steer_test", "align_test": "align_fixed",
            "observer_test_fixedctx": "observer_test"}
    entry = {"name": name, "runs": {k: str(runs[keys.get(k, k)]) for k in RUN_KEYS[name]},
             "status": "final"}
    path = mf.make_one(entry, fig_dir=tmp_path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    src = json.loads((tmp_path / f"{name}.source.json").read_text())
    assert all(s["git_commit"] == "abc" for s in src["sources"].values())


def test_patching_figure_for_the_exp1_design(runs, tmp_path):
    fig = mf.patching({"patching": runs["patching_exp1"]})
    assert fig.axes


def test_ablation_figure_without_the_observer_run(runs, tmp_path):
    entry = {"name": "ablation", "runs": {k: str(runs[k]) for k in ("ablation_select",
                                                                   "ablation_test")},
             "status": "final"}
    assert mf.make_one(entry, fig_dir=tmp_path).exists()


def test_observer_figures_without_the_optional_runs(runs, tmp_path):
    for name, keys in (("observer_summary", ["observer_fit", "observer_test"]),
                       ("observer_orders", ["observer_test"])):
        entry = {"name": name, "runs": {k: str(runs[k]) for k in keys}, "status": "final"}
        assert mf.make_one(entry, fig_dir=tmp_path).exists()


def test_readout_alignment_with_one_fixed_state_draws_bars(runs, tmp_path):
    """With --states / --state-from there is one state per position: per-state lines would be
    single points and draw nothing, so the figure switches to bars per stratum."""
    d = tmp_path / "align_fixed"
    d.mkdir()
    pd.DataFrame([{"position": p, "state": s, "depth": 50.0, "stratum": st, "n": 50,
                   "decoder_accuracy": 0.9, "llm_accuracy": 0.6}
                  for p, s in (("query_item", 16), ("decision", 20))
                  for st in ("all", "m=2 breaks", "m=2 continues")]
                 ).to_csv(d / "profile.csv", index=False)
    fig = mf.readout_alignment({"align": d})
    assert all(len(ax.patches) == 4 for ax in fig.axes)  # 2 strata x (decoder, LLM)


def test_smoke_figures_are_quarantined(runs, tmp_path):
    entry = {"name": "h2_profile", "runs": {"h2": str(runs["h2"])}, "status": "smoke"}
    path = mf.make_one(entry, fig_dir=tmp_path)
    assert path.parent == tmp_path / "smoke"


def test_pending_and_bad_entries(runs, tmp_path):
    assert mf.make_one({"name": "h2_profile", "runs": {"h2": "results/<todo>"}}) is None
    assert mf.make_one({"name": "h2_profile", "runs": None}) is None
    with pytest.raises(ValueError):
        mf.make_one({"name": "h2_profile", "runs": {"h2": str(runs["h2"])}, "status": "draft"},
                    fig_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        mf.make_one({"name": "h2_profile", "runs": {"h2": str(runs["h2"]) + "_missing"}},
                    fig_dir=tmp_path)


def test_manifests_reference_known_functions():
    for name in ("manifest.yaml", "manifest_smoke.yaml"):
        entries = yaml.safe_load((io.REPO_ROOT / "figures" / name).read_text())["figures"]
        for e in entries:
            assert e.get("fn", e["name"]) in mf.FIGURES, e["name"]
            assert e.get("status", "final") in ("final", "exploratory", "smoke")
