"""Simulated manifold capacity (T-027) against known answers."""

import numpy as np
from scipy.special import comb

from icl_geometry.geometry.capacity import capacity, critical_dim, separability_curve, separable


def test_separable():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert separable(X, np.array([-1, 1, -1, 1.0]))  # split by the first coordinate
    assert not separable(X, np.array([-1, 1, 1, -1.0]))  # XOR


def test_cover_theorem_for_point_manifolds():
    """P points, random dichotomies: F(n) = 2^(1-P) sum_{k<=n} C(P-1, k); 1/2 at n = P/2 - 1."""
    rng = np.random.default_rng(0)
    P = 30
    X = rng.standard_normal((P, 100))
    dims = [8, 11, 14, 17, 20]
    curve = separability_curve(X, np.arange(P), dims, n_draws=150, dichotomies="random")
    exact = [2.0 ** (1 - P) * sum(comb(P - 1, k) for k in range(n + 1)) for n in dims]
    assert np.allclose(curve.fraction, exact, atol=0.12)
    assert abs(critical_dim(curve) - (P / 2 - 1)) < 1.5


def test_capacity_grows_with_separation():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((40, 30))
    labels = np.repeat([0, 1], 20)
    shift = np.zeros(30)
    shift[0] = 1.0
    far = capacity(noise + 6 * shift * labels[:, None], labels, n_draws=40)
    near = capacity(noise + 0.5 * shift * labels[:, None], labels, n_draws=40)
    assert far["n_star"] < near["n_star"] and far["alpha"] > near["alpha"]
