"""Jackknife intervals and the equivalence test (T-036), with known answers and the SNR-type
failure of the item bootstrap that motivated them."""

import numpy as np
from scipy.stats import norm

from icl_geometry.analysis.intervals import jackknife_interval, jackknife_se, tost_p


def test_jackknife_se_of_the_mean_is_the_standard_error():
    x = np.random.default_rng(0).normal(size=50)
    jack = np.array([np.delete(x, i).mean() for i in range(len(x))])
    assert np.isclose(jackknife_se(jack), x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = jackknife_interval(x.mean(), jack)
    assert np.isclose(hi - lo, 2 * norm.ppf(0.975) * jackknife_se(jack))


def snr(X, y):
    a, b = X[y == 0], X[y == 1]
    return ((b.mean(0) - a.mean(0)) ** 2).sum() / (a.var(0).sum() + b.var(0).sum())


def test_item_bootstrap_is_biased_for_snr_and_the_jackknife_is_conservative():
    rng = np.random.default_rng(1)
    d, n = 20, 24
    y = np.repeat([0, 1], n // 2)
    shift = 0.8 * (np.arange(d) == 0)
    # the T-036 failure: the percentile interval of a single SNR misses its own estimate
    X = rng.normal(size=(n, d)) + y[:, None] * shift
    est = snr(X, y)
    boots = []
    for _ in range(300):
        i = rng.integers(0, n, n)
        if len(set(y[i])) == 2:
            boots.append(snr(X[i], y[i]))
    assert np.mean(np.array(boots) > est) > 0.9
    assert np.percentile(boots, 2.5) > est
    # the jackknife SE of a difference of SNRs on the same items (the H2 form) is at least
    # the true sampling SD and not wildly larger
    ests, ses = [], []
    for _ in range(150):
        X1 = rng.normal(size=(n, d)) + y[:, None] * shift
        X2 = X1 + 0.5 * rng.normal(size=(n, d))
        ests.append(snr(X1, y) - snr(X2, y))
        jack = [snr(np.delete(X1, i, 0), np.delete(y, i)) - snr(np.delete(X2, i, 0),
                                                              np.delete(y, i))
                for i in range(n)]
        ses.append(jackknife_se(np.array(jack)))
    ratio = np.mean(ses) / np.std(ests)
    assert 1.0 < ratio < 2.5


def test_tost_p():
    assert tost_p(0.0, 0.01, 0.05) < 1e-5
    assert abs(tost_p(0.05, 0.01, 0.05) - 0.5) < 1e-9
    assert tost_p(0.2, 0.01, 0.05) > 0.99
    # p < 0.05 exactly when the 90% interval lies inside (-delta, delta)
    for est, se in ((0.0, 0.02), (0.01, 0.02), (0.03, 0.02), (-0.02, 0.01)):
        lo, hi = est - norm.ppf(0.95) * se, est + norm.ppf(0.95) * se
        assert (tost_p(est, se, 0.05) < 0.05) == (-0.05 < lo and hi < 0.05)
    assert np.isnan(tost_p(0.0, float("nan"), 0.05))
