"""scripts/run_exp1_observer.py: designs, derived quantities and the freeze guard (D-037)."""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from icl_geometry import io
from icl_geometry.analysis import observer as ob

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
spec_ = importlib.util.spec_from_file_location(
    "run_exp1_observer", io.REPO_ROOT / "scripts" / "run_exp1_observer.py")
ro = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(ro)


def synthetic(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    ms = rng.choice([2, 4], n)
    seqs = ["".join(rng.choice(["F", "S"], 4 if m == 2 else 8)) for m in ms]
    df = pd.DataFrame({"seq": seqs, "m": ms, "label_set": rng.choice(["foo_bar", "zip_zap"], n),
                       "sign": rng.choice([-1.0, 1.0], n), "llr": rng.normal(20, 30, n),
                       "proto": rng.normal(0.3, 0.5, n)})
    sp = ob.fit_sequence_prior(df.seq, df.label_set, rng.normal(0, 1, n),
                               alphas=np.array([0.5, 1.0]))
    return df, {"sequence_prior": sp, "k": 0.02}


def test_bayesian_design_recovers_planted_weights_and_derived_ratios():
    df, spec = synthetic()
    f = ro.features(df, spec)
    X = ro.design("bayesian", f)
    assert X.shape == (len(df), len(ro.BAYES_NAMES))
    w = np.array([1.5, 0.2, 2.0, -1.0, 0.1, 0.3, -0.5, 0.2, 0.3, 1.2])
    y = np.random.default_rng(1).random(len(df)) < expit(X @ w)
    est = ob.fit_logistic(X, y)
    assert np.allclose(est[4:6], w[4:6], atol=0.05)  # evidence weights per m
    d = ro.derived(w, f)
    k2 = f["m2"] > 0
    prior_sd = np.std(w[0] * f["T"][k2] + w[2] * f["L"][k2])
    assert d["prior_to_evidence_sd_m2"] == pytest.approx(prior_sd / np.std(w[4] * f["E"][k2]))
    assert d["evidence_weight_m4"] == pytest.approx(0.3)


def test_switching_observer_uses_the_evidence_branch_design():
    df, spec = synthetic(8000)
    f = ro.features(df, spec)
    Xev = ro.design("evidence branch", f)
    theta = np.r_[-0.5, 0.8, 1.5, 0.1, 0.3, -0.4, 0.1, 0.3, 1.0]
    assert Xev.shape[1] == len(theta) - 3
    p = ob.switching_prob(theta, f["P"], Xev)
    assert np.all((p > 0) & (p < 1))


def test_frozen_evaluation_refuses_an_uncommitted_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "FROZEN", "configs/__no_such_observer_file__.yaml")
    with pytest.raises(SystemExit, match="does not exist"):
        ro.frozen_spec_or_exit(dry_run=False)
    f = io.REPO_ROOT / "configs" / "__tmp_observer_frozen__.yaml"
    try:
        f.write_text("frozen: true\nmodels: {}\n")
        monkeypatch.setattr(ro, "FROZEN", "configs/__tmp_observer_frozen__.yaml")
        with pytest.raises(SystemExit, match="not committed"):
            ro.frozen_spec_or_exit(dry_run=False)
        spec, problems = ro.frozen_spec_or_exit(dry_run=True)
        assert spec["frozen"] and any("not committed" in p for p in problems)
    finally:
        f.unlink()
