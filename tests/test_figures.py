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
                  for st in ("all", "m=2 breaks", "m=2 continues")]
                 ).to_csv(d / "profile.csv", index=False)
    out["align"] = d

    d = _run(root, "ctxgeom")
    pd.DataFrame([{"condition": c, "attribute": a, "state": s, "depth": 100 * s / (N_STATES - 1),
                   "signal_diff": rng.normal(), "signal_diff_ci_low": -1, "signal_diff_ci_high": 1,
                   "loo_accuracy_context": rng.uniform(0.5, 1), "loo_accuracy_nodemo": 0.7}
                  for c in ("main", "random_label") for a in ("cued", "uncued")
                  for s in range(0, N_STATES, 4)]).to_csv(d / "profile.csv", index=False)
    out["ctxgeom"] = d

    d = _run(root, "labels")
    pd.DataFrame([{"m": m, "pattern_answer": pa, "layer": l_, "state": l_ + 1,
                   "mean_margin": rng.normal()}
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
            "h3_auroc": ["h3"], "h4_readout": ["jlens", "logit"], "h5_auroc": ["h5"]}


def test_every_figure_function_is_covered():
    assert set(RUN_KEYS) == set(mf.FIGURES)


@pytest.mark.parametrize("name", sorted(RUN_KEYS))
def test_figure_renders(name, runs, tmp_path):
    entry = {"name": name, "runs": {k: str(runs[k]) for k in RUN_KEYS[name]}, "status": "final"}
    path = mf.make_one(entry, fig_dir=tmp_path)
    assert path.exists() and path.with_suffix(".pdf").exists()
    src = json.loads((tmp_path / f"{name}.source.json").read_text())
    assert all(s["git_commit"] == "abc" for s in src["sources"].values())


def test_patching_figure_for_the_exp1_design(runs, tmp_path):
    fig = mf.patching({"patching": runs["patching_exp1"]})
    assert fig.axes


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
