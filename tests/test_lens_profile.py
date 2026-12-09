"""analysis/lens_profile.py: the per-layer regression of lens margins on the observer's signals
(D-038), its sufficient-statistic form and the category bootstrap."""

import numpy as np
import pytest

from icl_geometry.analysis import lens_profile as lp
from icl_geometry.analysis.exp1 import category_bootstrap


def synthetic(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    cats = [f"c{i}" for i in range(8)]
    a = rng.choice(cats, n)
    b = np.array([rng.choice([c for c in cats if c != x]) for x in a])
    labels = rng.choice([" foo", " bar", " zip", " zap"], n)
    offset = {" foo": 1.8, " bar": -1.8, " zip": 0.7, " zap": -0.7}
    Q, E = rng.normal(0, 0.4, n), rng.normal(6, 3.5, n)
    lab = np.array([offset[x] for x in labels])
    # layer 0: noise only; layer 1: evidence only; layer 2: both, scaled up 10x; output: both
    Y = np.column_stack([lab + rng.normal(0, 1, n),
                         lab + 0.05 * E + rng.normal(0, 1, n),
                         10 * (lab + 2.0 * Q + 0.05 * E + rng.normal(0, 1, n)),
                         lab + 2.0 * Q + 0.05 * E + rng.normal(0, 0.5, n)])
    return a, b, labels, Q, E, Y


def direct(labels, Q, E, y):
    """Standardised effects from an explicit least-squares fit with label dummies."""
    Z, k = lp.design_matrix(labels, Q, E, y[:, None])
    X = Z[:, : k + 2]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    def adj(v):
        out = v.astype(float).copy()
        for w in np.unique(labels):
            out[labels == w] -= v[labels == w].mean()
        return out
    sy = adj(y).std()
    return beta[k] * adj(Q).std() / sy, beta[k + 1] * adj(E).std() / sy


def test_gram_profile_matches_a_direct_fit_with_label_dummies():
    a, b, labels, Q, E, Y = synthetic()
    Z, k = lp.design_matrix(labels, Q, E, Y)
    prof = lp.profile_from_gram(Z.T @ Z, k)
    for j in range(Y.shape[1]):
        eQ, eE = direct(labels, Q, E, Y[:, j])
        assert prof["e_Q"][j] == pytest.approx(eQ, abs=1e-9)
        assert prof["e_E"][j] == pytest.approx(eE, abs=1e-9)
    assert np.allclose(prof["D"], prof["e_Q"] - prof["e_E"])
    assert prof["fidelity"][-1] == pytest.approx(1.0)


def test_planted_signals_and_scale_invariance():
    a, b, labels, Q, E, Y = synthetic(20000)
    Z, k = lp.design_matrix(labels, Q, E, Y)
    prof = lp.profile_from_gram(Z.T @ Z, k)
    assert abs(prof["e_Q"][0]) < 0.03 and abs(prof["e_E"][0]) < 0.03
    assert abs(prof["e_Q"][1]) < 0.03 and prof["e_E"][1] > 0.1
    assert prof["e_Q"][2] > 0.4 and prof["D"][2] > 0
    # layer 2 is the output's signal times 10 (with more noise): the effects do not see the scale
    Z2, _ = lp.design_matrix(labels, Q, E, np.column_stack([Y[:, 2] / 10, Y[:, 3]]))
    assert lp.profile_from_gram(Z2.T @ Z2, k)["e_Q"][0] == pytest.approx(prof["e_Q"][2])
    # the label offsets are absorbed: shifting one label word's margins changes nothing
    Y3 = Y.copy()
    Y3[labels == " foo", 1] += 5.0
    Z3, _ = lp.design_matrix(labels, Q, E, Y3)
    assert lp.profile_from_gram(Z3.T @ Z3, k)["e_E"][1] == pytest.approx(prof["e_E"][1])


def test_task_grams_sum_to_the_full_gram():
    a, b, labels, Q, E, Y = synthetic(3000)
    codes, ta, tb, cats = lp.task_codes(a, b)
    Z, k = lp.design_matrix(labels, Q, E, Y)
    grams = lp.task_grams(Z, codes, len(ta))
    assert np.allclose(grams.sum(0), Z.T @ Z)
    assert all(cats[ta[c]] == x and cats[tb[c]] == y for c, x, y in zip(codes, a, b, strict=True))


def test_bootstrap_weights_equal_repeating_prompts_by_category_counts():
    """A weighted sum of task Grams is the Gram of the prompts repeated count(a) * count(b)
    times, i.e. the resample of exp1.category_resamples."""
    a, b, labels, Q, E, Y = synthetic(3000)
    codes, ta, tb, cats = lp.task_codes(a, b)
    Z, k = lp.design_matrix(labels, Q, E, Y)
    grams = lp.task_grams(Z, codes, len(ta))
    W = lp.category_weights(ta, tb, len(cats), 3, seed=4)
    for w in W:
        rows = np.repeat(np.arange(len(a)), w[codes].astype(int))
        assert np.allclose(np.tensordot(w, grams, axes=1), Z[rows].T @ Z[rows])


def test_bootstrap_draws_match_the_project_category_bootstrap():
    """Same seed, same draws as exp1.category_bootstrap (checked on a plain mean)."""
    a, b, labels, Q, E, Y = synthetic(3000)
    codes, ta, tb, cats = lp.task_codes(a, b)
    W = lp.category_weights(ta, tb, len(cats), 50, seed=7)
    counts = np.bincount(codes, minlength=len(ta))
    sums = np.bincount(codes, Y[:, 1], len(ta))
    ours = (W * sums).sum(1) / (W * counts).sum(1)
    ref = category_bootstrap({"v": Y[:, 1]}, a, b, lambda mm: mm["v"], n_boot=50, seed=7)
    assert np.allclose(ours, ref)


def test_bootstrap_profiles_cover_the_estimate():
    a, b, labels, Q, E, Y = synthetic(8000)
    codes, ta, tb, cats = lp.task_codes(a, b)
    Z, k = lp.design_matrix(labels, Q, E, Y)
    grams = lp.task_grams(Z, codes, len(ta))
    draws = lp.bootstrap_profiles(grams, lp.category_weights(ta, tb, len(cats), 200), k)
    est = lp.profile_from_gram(grams.sum(0), k)
    lo, hi = np.nanpercentile(draws["e_E"], [2.5, 97.5], axis=0)
    assert np.all(lo <= est["e_E"]) and np.all(est["e_E"] <= hi)
    assert lo[1] > 0 and lo[0] < 0 < hi[0]


def test_onset_helpers():
    assert lp.first_reliable([-0.1, 0.0, 0.2, -0.1, 0.3]) == 2
    assert lp.first_reliable([-1, -1]) is None
    assert lp.sustained_from([-0.1, 0.2, -0.1, 0.3, 0.4]) == 3
    assert lp.sustained_from([0.1, 0.2]) == 0
    assert lp.sustained_from([0.1, -0.2]) is None
    assert lp.sustained_from([np.nan, 0.2]) == 1


def test_half_rise_and_layer_distribution():
    assert lp.half_rise([0.0, 0.1, 0.3, 0.6], 0.6) == 2
    assert lp.half_rise([0.0, 0.1], 0.6) is None
    assert lp.half_rise([0.5, 0.6], -0.1) is None
    d = lp.layer_distribution([10, 11, 12], [0, 2, 2, None])
    assert d["share_not_reached"] == 0.25 and d["median"] == 12
    assert d["ci_low"] >= 10 and d["ci_high"] <= 12
