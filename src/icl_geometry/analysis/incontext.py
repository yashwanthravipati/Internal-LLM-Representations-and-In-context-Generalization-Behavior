"""Learners on in-context representations, and decoders of the answer (T-027; exploratory).

Learners: per prompt, at one state index, the query's state q and its 2m demos' states D_k
(prompt order k), with `is_correct[k]` = demo k shows the query's correct label. Margins are
positive when the correct label wins:

* `prototype`: (q - (p_a + p_b) / 2) . (p_a - p_b) / |p_a - p_b|^2, p = class means (T-025's
  learner, here on the states inside the prompt).
* `exemplar`: (d_b - d_a) / (d_b + d_a), nearest squared distance to a demo of each class.
* `gcm_<c>`: generalized context model (Nosofsky 1986). Similarity s_k = exp(-c d_k / median d),
  d_k the Euclidean distance; P(correct) = sum of s over correct-label demos / sum of s;
  margin = log-odds. Large c tends to the nearest exemplar, c -> 0 to indifference.
* `recency_<l>`: prototypes with demo weights exp(l k / (2m - 1)), so later demos count more
  (l = 0 is the plain prototype). The order effects of T-026 suggest the model weighs recent
  demos.

Decoders (`cv_decoder_scores`): does a linear readout of the state recover the right answer
where the model's own readout does not (Kirsanov et al. 2025: example and order sensitivity as
readout misalignment)? Out-of-fold scores, folds keep groups (category pairs) together.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


def _weighted_means(D: np.ndarray, w: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, ...]:
    wa, wb = w * A, w * ~A
    pa = np.einsum("nk,nkd->nd", wa, D) / wa.sum(1, keepdims=True)
    pb = np.einsum("nk,nkd->nd", wb, D) / wb.sum(1, keepdims=True)
    return pa, pb


def _proto_margin(q, pa, pb):
    diff = pa - pb
    return np.einsum("nd,nd->n", q - (pa + pb) / 2, diff) / (np.einsum("nd,nd->n", diff, diff)
                                                              + EPS)


def learner_margins(q: np.ndarray, D: np.ndarray, is_correct: np.ndarray,
                    gcm_c: tuple[float, ...] = (1.0, 4.0),
                    recency: tuple[float, ...] = (2.0,)) -> dict[str, np.ndarray]:
    """q [n, d], D [n, 2m, d] (prompt order), is_correct [n, 2m] bool -> {learner: [n]}."""
    q, D = np.asarray(q, dtype=np.float64), np.asarray(D, dtype=np.float64)
    A = np.asarray(is_correct, dtype=bool)
    n, k, _ = D.shape
    out = {}
    pa, pb = _weighted_means(D, np.ones((n, k)), A)
    out["prototype"] = _proto_margin(q, pa, pb)
    d2 = ((D - q[:, None]) ** 2).sum(-1)
    da = np.where(A, d2, np.inf).min(1)
    db = np.where(~A, d2, np.inf).min(1)
    out["exemplar"] = (db - da) / (db + da + EPS)
    dist = np.sqrt(d2)
    scale = np.median(dist, axis=1, keepdims=True) + EPS
    for c in gcm_c:
        logs = -c * dist / scale
        logs -= logs.max(1, keepdims=True)
        s = np.exp(logs)
        pc = (s * A).sum(1) / s.sum(1)
        pc = np.clip(pc, 1e-9, 1 - 1e-9)
        out[f"gcm_{c:g}"] = np.log(pc) - np.log1p(-pc)
    pos = np.arange(k) / max(k - 1, 1)
    for lam in recency:
        w = np.broadcast_to(np.exp(lam * pos), (n, k))
        pa, pb = _weighted_means(D, w, A)
        out[f"recency_{lam:g}"] = _proto_margin(q, pa, pb)
    return out


def two_class_geometry(X: np.ndarray, y: np.ndarray, capacity_draws: int = 20,
                       dims: list[int] | None = None, seed: int = 0) -> dict[str, float]:
    """Separability of two classes of points X [n, d] (y bool), for the fixed-context
    comparison (one demo context, many query items):

    * loo_accuracy: leave-one-out nearest-centroid accuracy;
    * signal, dimension: Sorscher's normalized centroid distance and participation-ratio
      dimension, averaged over the two directions (geometry/sorscher.py);
    * n_star: critical dimension of the simulated capacity (geometry/capacity.py; lower is
      more separable), NaN if capacity_draws is 0."""
    from icl_geometry.geometry.capacity import capacity
    from icl_geometry.geometry.sorscher import manifold_stats, pair_terms

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    nan = float("nan")
    if y.sum() < 2 or (~y).sum() < 2:
        return {"loo_accuracy": nan, "signal": nan, "dimension": nan, "n_star": nan}
    s1, s0 = X[y].sum(0), X[~y].sum(0)
    n1, n0 = y.sum(), (~y).sum()
    own = np.where(y[:, None], (s1 - X) / (n1 - 1), (s0 - X) / (n0 - 1))
    other = np.where(y[:, None], s0 / n0, s1 / n1)
    loo = float((((X - own) ** 2).sum(1) < ((X - other) ** 2).sum(1)).mean())
    a, b = manifold_stats(X[y]), manifold_stats(X[~y])
    ab, ba = pair_terms(a, b), pair_terms(b, a)
    n_star = nan
    if capacity_draws:
        n_star = capacity(X, y.astype(int), dims, capacity_draws, "one_vs_rest", seed)["n_star"]
    return {"loo_accuracy": loo, "signal": (ab["signal"] + ba["signal"]) / 2,
            "dimension": (ab["D_a"] + ba["D_a"]) / 2, "n_star": n_star}


def cv_decoder_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str = "ridge",
                      train_mask: np.ndarray | None = None, n_folds: int = 5) -> np.ndarray:
    """Out-of-fold decision scores (> 0: class 1) of a linear decoder of y from X.

    kind "prototype": the class-mean difference with a midpoint threshold (no free parameters);
    "ridge": standardized ridge classifier, regularization chosen by internal CV. With
    `train_mask`, folds train only on masked rows but score every held-out row."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=bool)
    mask = np.ones(len(y), dtype=bool) if train_mask is None else np.asarray(train_mask, bool)
    scores = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups):
        tr = tr[mask[tr]]
        if kind == "prototype":
            m1, m0 = X[tr][y[tr]].mean(0), X[tr][~y[tr]].mean(0)
            scores[te] = (X[te] - (m1 + m0) / 2) @ (m1 - m0)
        elif kind == "ridge":
            clf = make_pipeline(StandardScaler(),
                                RidgeClassifierCV(alphas=np.logspace(0, 5, 6)))
            clf.fit(X[tr], y[tr])
            scores[te] = clf.decision_function(X[te])
        else:
            raise ValueError(kind)
    return scores
