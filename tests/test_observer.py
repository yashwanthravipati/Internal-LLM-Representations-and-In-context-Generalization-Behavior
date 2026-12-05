"""analysis/observer.py (D-037) on data with known answers."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from icl_geometry.analysis import observer as ob


def test_dbm_with_full_persistence_is_laplaces_rule():
    """alpha = 1: a static rate with a uniform prior, so P(next = 1) = (k + 1) / (n + 2)."""
    for obs in ([], [1], [1, 1, 0], [0, 0, 0, 1, 0]):
        k, n = sum(obs), len(obs)
        assert ob.dbm_predictive(obs, 1.0) == pytest.approx((k + 1) / (n + 2), abs=1e-3)
    assert ob.dbm_predictive([1, 1, 1], 0.0) == pytest.approx(0.5, abs=1e-9)  # no memory


def test_dbm_weights_recent_observations_more_when_alpha_is_low():
    a = ob.dbm_predictive([0, 0, 0, 1], 0.5)
    b = ob.dbm_predictive([1, 0, 0, 0], 0.5)
    assert a > b  # the same counts, the recent 1 counts more
    assert ob.dbm_predictive([0, 0, 0, 1], 1.0) == pytest.approx(
        ob.dbm_predictive([1, 0, 0, 0], 1.0), abs=1e-9)


def test_sequence_features_have_the_expected_signs():
    f = ob.sequence_prior_features(["FSFS", "SFSF", "FFSS"], 0.8, 0.8)
    assert f[0, 0] > 0 and f[1, 0] < 0  # alternation continues: FSFS -> F, SFSF -> S
    assert f[2, 0] < 0  # FFSS: transitions R, A, R -> the last label (S) is expected
    assert abs(f[0, 1]) < 0.3  # balanced labels: weak label-identity lean


def test_fit_sequence_prior_recovers_planted_weights():
    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(["F", "S"], 8)) for _ in range(3000)]
    sets = rng.choice(["foo_bar", "zip_zap"], 3000)
    f = ob.sequence_prior_features(seqs, 0.6, 0.9)
    y = 0.8 * f[:, 0] + 0.3 * f[:, 1] + np.where(sets == "zip_zap", -0.4, 0.1)
    fit = ob.fit_sequence_prior(seqs, sets, y, alphas=np.array([0.3, 0.6, 0.9]))
    assert (fit["alpha_trans"], fit["alpha_label"]) == (0.6, 0.9)
    assert np.allclose(fit["coef"], [0.8, 0.3, 0.1, -0.4], atol=1e-6)
    assert np.allclose(ob.predict_sequence_prior(fit, seqs, sets), y, atol=1e-6)


def _toy_reps(rng, d=12, n_cat=6, per=40, noise=1.0, spread=1.5):
    cov_sd = np.linspace(0.5, 2.0, d) * noise  # anisotropic shared noise
    centers = rng.normal(0, spread, (n_cat, d))
    items, R, cats = [], [], []
    for c in range(n_cat):
        for i in range(per):
            items.append(f"c{c}_{i}")
            R.append(centers[c] + rng.normal(0, 1, d) * cov_sd)
            cats.append(f"c{c}")
    return np.array(R), items, np.array(cats)


def _toy_prompts(rng, items, cats, n, m=2):
    rows = []
    for _ in range(n):
        a, b = rng.choice(np.unique(cats), 2, replace=False)
        ia = [it for it in items if it.startswith(a + "_")]
        ib = [it for it in items if it.startswith(b + "_")]
        pick_a = rng.choice(ia, m + 1, replace=False)
        rows.append({"a": a, "b": b, "m": m, "query_item": pick_a[m],
                     "demos": [{"item": x, "category": a} for x in pick_a[:m]]
                     + [{"item": x, "category": b} for x in rng.choice(ib, m, replace=False)]})
    return pd.DataFrame(rows)


def _geom(R, cats):
    return ob.pair_out_geometry(R, np.arange(len(R)), cats)


def test_pair_out_llr_matches_a_direct_computation():
    """The Woodbury downdate equals building Sigma from the other categories explicitly."""
    rng = np.random.default_rng(4)
    R, items, cats = _toy_reps(rng, d=10, n_cat=5, per=6)
    pos = {it: i for i, it in enumerate(items)}
    df = _toy_prompts(rng, items, cats, 40, m=2)
    geom = _geom(R, cats)
    for lam in (0.3, 1.0):
        got = ob.pair_out_llr(df, geom, pos, lam)
        for r, row in enumerate(df.itertuples()):
            keep = ~np.isin(cats, [row.a, row.b])
            X = np.concatenate([R[(cats == c)] - R[(cats == c)].mean(0)
                                for c in np.unique(cats[keep])])
            n_out = len(X) - len(np.unique(cats[keep]))
            S = X.T @ X / n_out
            Sig = (1 - lam) * S + lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
            xa = R[[pos[d["item"]] for d in row.demos if d["category"] == row.a]].mean(0)
            xb = R[[pos[d["item"]] for d in row.demos if d["category"] == row.b]].mean(0)
            x = R[pos[row.query_item]]
            want = (xa - xb) @ np.linalg.solve(Sig * 1.5, x - (xa + xb) / 2)
            assert got[r] == pytest.approx(want, rel=1e-8, abs=1e-10)


def test_covariance_with_the_prompt_items_leaks_and_pair_out_does_not():
    """Fewer items than dimensions: whitening with a covariance that contains the query makes
    an almost perfect observer from directions in which every item sits on its category mean;
    leaving the prompt's categories out removes that."""
    rng = np.random.default_rng(5)
    R, items, cats = _toy_reps(rng, d=120, n_cat=8, per=10, noise=3.0, spread=0.5)
    pos = {it: i for i, it in enumerate(items)}
    df = _toy_prompts(rng, items, cats, 1500, m=2)
    X = np.concatenate([R[cats == c] - R[cats == c].mean(0) for c in np.unique(cats)])
    s, V = np.linalg.eigh(X.T @ X / (len(X) - 8))
    s = np.clip(s, 0, None)
    lam = 0.05
    Rw = (R @ V) / np.sqrt((1 - lam) * s + lam * s.mean())  # in-sample, the leaky version
    leaky = []
    for row in df.itertuples():
        xa = Rw[[pos[d["item"]] for d in row.demos if d["category"] == row.a]].mean(0)
        xb = Rw[[pos[d["item"]] for d in row.demos if d["category"] == row.b]].mean(0)
        leaky.append((xa - xb) @ (Rw[pos[row.query_item]] - (xa + xb) / 2))
    acc_leaky = (np.array(leaky) > 0).mean()
    geom = _geom(R, cats)
    acc_out = (ob.pair_out_llr(df, geom, pos, lam) > 0).mean()
    acc_euclid = (ob.pair_out_llr(df, geom, pos, 1.0) > 0).mean()
    assert acc_leaky > 0.97
    assert acc_out < 0.9 and acc_euclid < 0.9


def test_pair_out_llr_is_the_posterior_and_calibrates_near_one():
    """With correctly specified Gaussian categories (shared covariance) and many items, the LLR
    is the posterior log-odds up to estimation noise, so the calibration factor is close to 1
    and the Bayesian observer beats the Euclidean prototype (lam = 1) on anisotropic noise."""
    rng = np.random.default_rng(1)
    R, items, cats = _toy_reps(rng)
    pos = {it: i for i, it in enumerate(items)}
    df = _toy_prompts(rng, items, cats, 4000)
    geom = _geom(R, cats)
    llr_bayes = ob.pair_out_llr(df, geom, pos, 0.0 + 1e-9)
    llr_proto = ob.pair_out_llr(df, geom, pos, 1.0)
    k = ob.calibrate_llr(llr_bayes)
    assert 0.5 < k < 1.5
    assert (llr_bayes > 0).mean() > (llr_proto > 0).mean()


def test_pair_sdt_recovers_planted_sensitivity_and_criterion():
    rng = np.random.default_rng(2)
    rows = []
    for _ in range(20000):
        is_a = rng.random() < 0.5
        z = rng.normal(1.0 if is_a else -1.0, 1.0) + 0.3  # d' = 2, criterion +0.3 toward a
        margin = z if is_a else -z
        rows.append({"a": "ant" if is_a else "bee", "b": "bee" if is_a else "ant", "m": 2,
                     "margin": margin, "correct": margin > 0, "demo_set": rng.integers(12)})
    t = ob.pair_sdt(pd.DataFrame(rows))
    assert len(t) == 1
    assert t.dprime.iloc[0] == pytest.approx(2.0, abs=0.05)
    assert t.criterion.iloc[0] == pytest.approx(0.3, abs=0.05)
    assert ob.sensitivity_from_auroc(t.auroc.iloc[0]) == pytest.approx(2.0, abs=0.08)


def test_theory_pairs_combine_the_two_directions():
    tasks = pd.DataFrame({"a": ["x", "y"], "b": ["y", "x"], "m": [2, 2], "snr": [1.0, 0.4],
                          "theory_error": [0.2, 0.4]})
    t = ob.theory_pairs(tasks)
    assert t.theory_sensitivity.iloc[0] == pytest.approx(1.4)
    assert t.theory_criterion.iloc[0] == pytest.approx(0.3)
    assert t.theory_error.iloc[0] == pytest.approx(0.3)


def test_logistic_and_switching_fits_recover_planted_parameters():
    rng = np.random.default_rng(3)
    n = 40000
    prior, ev = rng.normal(0, 1.5, n), rng.normal(0.8, 1.0, n)
    s = rng.choice([-1.0, 1.0], n)
    y = rng.random(n) < expit(0.9 * prior + 0.5 * ev - 0.2 * s)
    w = ob.fit_logistic(np.column_stack([prior, ev, s]), y)
    assert np.allclose(w, [0.9, 0.5, -0.2], atol=0.06)
    Xev = np.column_stack([ev, s])
    theta = np.array([-1.0, 1.0, 2.0, 1.5, 0.0])  # c0, c1, kappa, w_e, b
    y2 = rng.random(n) < ob.switching_prob(theta, prior, Xev)
    est = ob.fit_switching(prior, Xev, y2)
    ll_true = ob.loglik(y2, ob.switching_prob(theta, prior, Xev)).sum()
    ll_est = ob.loglik(y2, ob.switching_prob(est, prior, Xev)).sum()
    assert ll_est >= ll_true - 5  # at least as good as the planted parameters
    assert est[3] == pytest.approx(1.5, abs=0.4)
