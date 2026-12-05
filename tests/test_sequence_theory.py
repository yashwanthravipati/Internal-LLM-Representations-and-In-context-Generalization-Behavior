"""Sorscher theory with a sequence prior (method B): known-answer tests on simulated data."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from icl_geometry.analysis.sequence_theory import (
    cv_predict,
    design_columns,
    design_matrix,
    fit_probit,
    order_features,
    predict,
    scores,
)

SEQS = ["0101", "1010", "0011", "1100", "0110", "1001"]


def simulate(seed=0, n_tasks=200, per_task=24, alpha=0.6, gamma_alt=1.5, beta_bar=-0.3):
    from icl_geometry.analysis.order import pattern, pattern_answer

    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tasks):
        snr = rng.uniform(0.5, 2.5)
        for _ in range(per_task):
            s = SEQS[rng.integers(6)]
            lab = rng.choice([" foo", " bar"])
            rows.append({"a": f"a{t}", "b": "b", "m": 2, "pair": f"p{t % 40}", "snr": snr,
                         "seq": s, "pattern": pattern(s), "pattern_answer": pattern_answer(s),
                         "last_correct": float(s[-1] == "1"), "correct_label": lab})
    df = pd.DataFrame(rows)
    of = order_features(df)
    z = alpha * df.snr + gamma_alt * (of.alt_continues - of.alt_breaks) + \
        beta_bar * (df.correct_label == " bar")
    df["correct"] = rng.random(len(df)) < norm.cdf(z)
    return df


def test_probit_recovers_planted_parameters():
    df = simulate()
    X, off, names = design_matrix(df, "theory + order", [" foo", " bar"])
    w = dict(zip(names, fit_probit(X, df.correct, off), strict=True))
    assert abs(w["alpha"] - 0.6) < 0.1
    assert abs(w["gamma_alt_continues"] - 1.5) < 0.3 and abs(w["gamma_alt_breaks"] + 1.5) < 0.3
    assert abs(w["beta_bar"] + 0.3) < 0.15 and abs(w["beta_foo"]) < 0.2
    assert abs(w["gamma_block_continues"]) < 0.25


def test_plain_theory_is_phi_of_snr():
    df = simulate(n_tasks=20)
    X, off, names = design_matrix(df, "theory", [" foo", " bar"])
    assert names == [] and X.shape[1] == 0
    np.testing.assert_allclose(predict(X, np.zeros(0), off), norm.cdf(df.snr))


def test_order_model_beats_theory_when_order_matters():
    df = simulate()
    labels = [" foo", " bar"]
    y = df.correct.to_numpy(float)
    s_theory = scores(y, cv_predict(df, "theory_alpha", labels, df.pair.to_numpy()))
    s_full = scores(y, cv_predict(df, "theory + order", labels, df.pair.to_numpy()))
    assert s_full["loglik"] > s_theory["loglik"] + 0.05
    assert s_full["answer_agreement"] > s_theory["answer_agreement"]
    assert np.isfinite(s_full["auroc"]) and s_full["brier"] < s_theory["brier"]


def test_convergence_flag_uses_the_gradient_not_the_optimizer_status():
    """Second review: BFGS reports success=False ("precision loss") at converged fits, which
    would make the confirmatory runner refuse a good P6-B fit."""
    df = simulate()
    X, off, _ = design_matrix(df, "theory + order", [" foo", " bar"])
    w, ok = fit_probit(X, df.correct.to_numpy(float), off, return_success=True)
    assert ok and np.allclose(w, fit_probit(X, df.correct.to_numpy(float), off))
    from icl_geometry.analysis import sequence_theory as st

    old_tol, st.GRAD_TOL = st.GRAD_TOL, 0.0  # no fit has an exactly zero gradient
    try:
        assert not fit_probit(X, df.correct.to_numpy(float), off, return_success=True)[1]
    finally:
        st.GRAD_TOL = old_tol


def test_design_columns_reproduce_the_named_models():
    df = simulate(n_tasks=40)
    labels = [" foo", " bar"]
    for snr, order, name in ((True, True, "theory + order"), (False, True, "order")):
        X0, off, _ = design_matrix(df, name, labels)
        X1, _ = design_columns(df, labels, snr=snr, order=order)
        p0 = predict(X0, fit_probit(X0, df.correct, off), off)
        p1 = predict(X1, fit_probit(X1, df.correct), np.zeros(len(df)))
        assert np.allclose(p0, p1, atol=1e-4)


def test_evidence_column_gets_its_own_gain():
    rng = np.random.default_rng(1)
    df = simulate(n_tasks=150, alpha=0.0)
    df["ev"] = rng.normal(size=len(df))
    z = 0.8 * df.ev + (df.correct_label == " bar") * -0.3
    df["correct"] = rng.random(len(df)) < norm.cdf(z)
    X, names = design_columns(df, [" foo", " bar"], evidence=("ev",))
    w = dict(zip(names, fit_probit(X, df.correct), strict=True))
    assert abs(w["w_ev"] - 0.8) < 0.1 and abs(w["beta_bar"] + 0.3) < 0.15


def test_m_intercepts_absorb_a_shift_between_m():
    rng = np.random.default_rng(2)
    df = pd.concat([simulate(seed=3, n_tasks=60).assign(m=2),
                    simulate(seed=4, n_tasks=60).assign(m=4)], ignore_index=True)
    z = 0.2 + 1.0 * (df.m == 4)
    df["correct"] = rng.random(len(df)) < norm.cdf(z)
    X, names = design_columns(df, [" foo", " bar"], m_levels=[2, 4])
    w = dict(zip(names, fit_probit(X, df.correct), strict=True))
    assert abs(w["delta_m4"] - 1.0) < 0.15
