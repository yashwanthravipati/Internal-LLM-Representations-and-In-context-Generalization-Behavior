"""Simulated manifold capacity (Chung, Lee & Sompolinsky 2018), as estimated by Kirsanov,
Chou, Cho & Chung (2025, App. A.3.2). T-027.

A complement to Sorscher's few-shot SNR: capacity asks how many dimensions an *ideal* linear
readout needs to separate category manifolds, not how a prototype learner does from m examples.

Points X [N, D] with class labels (P classes). For a projection dimension n, draw a Gaussian
random projection S [n, D] and a dichotomy of the classes, and test whether a hyperplane (with
bias) puts every point of each class on its side. F(n) is the fraction of (projection,
dichotomy) draws that are separable; the critical dimension n* is where F(n) crosses 1/2
(linear interpolation), and the capacity is alpha = P / n*.

Dichotomies: "one_vs_rest" (Kirsanov et al.: each class against all others; with P = 2 this
is the single a-vs-b split) or "random" (Chung et al.: random +/-1 label per class, all-same
labellings excluded).

Known answer (Cover 1965): P points in general position with random dichotomies are separable
by an affine hyperplane in n dimensions with probability 2^(1-P) sum_{k<=n} C(P-1, k), which is
1/2 at n = P/2 - 1, so alpha ~ 2 for point manifolds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def separable(X: np.ndarray, y: np.ndarray) -> bool:
    """Whether some (w, b) gives y_i (w . x_i + b) >= 1 for all i (LP feasibility)."""
    n, d = X.shape
    A = -y[:, None] * np.hstack([X, np.ones((n, 1))])
    res = linprog(np.zeros(d + 1), A_ub=A, b_ub=-np.ones(n), bounds=[(None, None)] * (d + 1),
                  method="highs")
    return res.status == 0


def _dichotomies(n_classes: int, kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """[n, P] arrays of +/-1 per class."""
    if kind == "one_vs_rest":
        base = -np.ones((n_classes, n_classes)) + 2 * np.eye(n_classes)
        return base[rng.integers(0, n_classes, n)]
    if kind == "random":
        out = []
        while len(out) < n:
            s = rng.choice([-1.0, 1.0], n_classes)
            if abs(s.sum()) < n_classes:  # at least one class on each side
                out.append(s)
        return np.array(out)
    raise ValueError(kind)


def separability_curve(X: np.ndarray, labels: np.ndarray, dims: list[int] | None = None,
                       n_draws: int = 50, dichotomies: str = "one_vs_rest",
                       seed: int = 0) -> pd.DataFrame:
    """F(n): fraction of (random projection, dichotomy) draws that are linearly separable."""
    X = np.asarray(X, dtype=np.float64)
    classes, lab = np.unique(labels, return_inverse=True)
    if dims is None:
        top = min(len(X), X.shape[1])
        dims = sorted({int(v) for v in np.round(np.geomspace(1, top, 16))})
    rng = np.random.default_rng(seed)
    rows = []
    for n in dims:
        signs = _dichotomies(len(classes), dichotomies, n_draws, rng)
        hits = 0
        for s in signs:
            S = rng.standard_normal((X.shape[1], n)) / np.sqrt(n)
            hits += separable(X @ S, s[lab])
        rows.append({"dim": n, "fraction": hits / n_draws})
    return pd.DataFrame(rows)


def critical_dim(curve: pd.DataFrame, level: float = 0.5) -> float:
    """First n at which F(n) reaches `level`, interpolated linearly; NaN if it never does,
    and the smallest dim if F already exceeds it there."""
    d, f = curve.dim.to_numpy(dtype=float), curve.fraction.to_numpy(dtype=float)
    above = np.flatnonzero(f >= level)
    if not len(above):
        return float("nan")
    i = above[0]
    if i == 0:
        return float(d[0])
    return float(d[i - 1] + (level - f[i - 1]) * (d[i] - d[i - 1]) / (f[i] - f[i - 1]))


def capacity(X: np.ndarray, labels: np.ndarray, dims: list[int] | None = None,
             n_draws: int = 50, dichotomies: str = "one_vs_rest", seed: int = 0) -> dict:
    """{"alpha": P / n*, "n_star": n*, "curve": F(n)}."""
    curve = separability_curve(X, labels, dims, n_draws, dichotomies, seed)
    n_star = critical_dim(curve)
    return {"alpha": len(np.unique(labels)) / n_star if np.isfinite(n_star) else float("nan"),
            "n_star": n_star, "curve": curve}
