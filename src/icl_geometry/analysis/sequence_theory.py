"""Sorscher's theory with a sequence prior: a probit model of the LLM's answer (method B, D-024;
exploratory until frozen on val).

Eq. 1 predicts the error of a prototype learner as H(SNR) = 1 - Phi(SNR), i.e.
P(correct) = Phi(SNR): in signal-detection terms SNR is the discriminability of the two
categories. The LLM also continues the pattern of the demo labels (T-026), which acts like a
criterion shift that depends on the sequence. Per prompt:

    P(correct) = Phi(alpha * SNR_task + sum_k gamma_k * order_k + beta_label)

* SNR_task: Eq. 1's SNR for the prompt's task (query category vs the other, m demos each),
  from neutral representations or any other representation (method A).
* order features, relative to the correct label: the answer continues / breaks an alternating
  sequence, continues / breaks a blocked one, and the last demo shows the correct label.
* beta_label: one intercept per correct label (a label prior), the first label as reference.

Special cases: alpha = 1 with nothing else is Sorscher's prediction itself ("theory"); alpha
fitted alone is the existing SNR-gain fit ("theory_alpha", analysis/exp1.fit_snr_gain).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

ORDER_FEATURES = ["alt_continues", "alt_breaks", "block_continues", "block_breaks",
                  "last_correct"]

MODELS = {
    # name: (uses SNR, fits alpha, order features, label intercepts)
    "theory": (True, False, False, False),
    "theory_alpha": (True, True, False, True),
    "order": (False, False, True, True),
    "theory + order": (True, True, True, True),
}


def order_features(df: pd.DataFrame) -> pd.DataFrame:
    """Order indicators from `pattern`, `pattern_answer` and `last_correct`
    (analysis.order.add_order_columns); last_correct is centred (+1 / -1)."""
    out = pd.DataFrame(index=df.index)
    for p, short in (("alternating", "alt"), ("blocked", "block")):
        for a in ("continues", "breaks"):
            out[f"{short}_{a}"] = ((df.pattern == p) & (df.pattern_answer == a)).astype(float)
    out["last_correct"] = 2 * df.last_correct.astype(float) - 1
    return out


def design_matrix(df: pd.DataFrame, model: str, labels: list[str]) -> tuple[np.ndarray,
                                                                              np.ndarray,
                                                                              list[str]]:
    """(X, offset, column names) for one model. The offset carries SNR when alpha is fixed."""
    use_snr, fit_alpha, use_order, use_labels = MODELS[model]
    cols, names = [], []
    offset = np.zeros(len(df))
    if use_snr:
        if fit_alpha:
            cols.append(df.snr.to_numpy(float))
            names.append("alpha")
        else:
            offset = df.snr.to_numpy(float)
    if use_order:
        of = order_features(df)
        for c in ORDER_FEATURES:
            cols.append(of[c].to_numpy())
            names.append(f"gamma_{c}")
    if use_labels:
        cols.append(np.ones(len(df)))
        names.append(f"beta_{labels[0].strip()}")
        for lab in labels[1:]:
            cols.append((df.correct_label == lab).to_numpy(float))
            names.append(f"beta_{lab.strip()}")
    X = np.column_stack(cols) if cols else np.zeros((len(df), 0))
    return X, offset, names


def design_columns(df: pd.DataFrame, labels: list[str], snr: bool = False, order: bool = False,
                   evidence: tuple[str, ...] = (),
                   m_levels: list[int] | None = None) -> tuple[np.ndarray, list[str]]:
    """(X, column names) with every coefficient fitted: a gain on SNR (`snr`), the order
    indicators (`order`), one gain per per-prompt evidence column (`evidence`, e.g. an
    in-context learner's margin), an intercept per m after the first of `m_levels` (the MODELS
    have none, so prompts with no simple pattern share one baseline across m) and the label
    intercepts. snr + order reproduces the "theory + order" model of MODELS; order alone,
    "order"."""
    cols, names = [], []
    for m in (m_levels or [])[1:]:
        cols.append((df.m == m).to_numpy(float))
        names.append(f"delta_m{m}")
    if snr:
        cols.append(df.snr.to_numpy(float))
        names.append("alpha")
    for c in evidence:
        cols.append(df[c].to_numpy(float))
        names.append(f"w_{c}")
    if order:
        of = order_features(df)
        for c in ORDER_FEATURES:
            cols.append(of[c].to_numpy())
            names.append(f"gamma_{c}")
    cols.append(np.ones(len(df)))
    names.append(f"beta_{labels[0].strip()}")
    for lab in labels[1:]:
        cols.append((df.correct_label == lab).to_numpy(float))
        names.append(f"beta_{lab.strip()}")
    return np.column_stack(cols), names


GRAD_TOL = 1e-6  # convergence: largest |gradient| of the summed NLL, per prompt


def fit_probit(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None,
               ridge: float = 1e-6, return_success: bool = False):
    """Maximum-likelihood probit coefficients for P(y = 1) = Phi(X w + offset); with
    `return_success`, (w, converged). Converged means the largest |gradient| of the summed
    negative log-likelihood is below GRAD_TOL per prompt. BFGS's own `success` flag is not
    used: it reports failure ("precision loss") at fits that have converged, as on 2 of 30
    midterm refits with tiny gradients (second review)."""
    y = np.asarray(y, dtype=float)
    off = np.zeros(len(y)) if offset is None else offset
    if X.shape[1] == 0:
        return (np.zeros(0), True) if return_success else np.zeros(0)
    s = 2 * y - 1

    def nll(w):
        z = s * (X @ w + off)
        return -norm.logcdf(z).sum() + ridge * w @ w

    def grad(w):
        z = s * (X @ w + off)
        lam = np.exp(norm.logpdf(z) - norm.logcdf(z))  # inverse Mills ratio
        return -X.T @ (s * lam) + 2 * ridge * w

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    if not return_success:
        return res.x
    g = grad(res.x)
    ok = bool(np.all(np.isfinite(res.x)) and np.max(np.abs(g)) <= GRAD_TOL * max(len(y), 1))
    return res.x, ok


def predict(X: np.ndarray, w: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """P(correct)."""
    return norm.cdf((X @ w if len(w) else 0.0) + offset)


def cv_predict(df: pd.DataFrame, model: str, labels: list[str], groups: np.ndarray,
               n_folds: int = 5, converged: list[bool] | None = None) -> np.ndarray:
    """Out-of-fold P(correct); folds keep groups (category pairs) together. Each fold fit's
    convergence is appended to `converged` if given."""
    X, off, _ = design_matrix(df, model, labels)
    y = df.correct.to_numpy(float)
    out = np.full(len(df), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups):
        w, ok = fit_probit(X[tr], y[tr], off[tr], return_success=True)
        if converged is not None:
            converged.append(ok)
        out[te] = predict(X[te], w, off[te])
    return out


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Mean log-likelihood per prompt, Brier score, and how often the predicted answer
    (p > 0.5: the model will be right) matches what the LLM did."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, dtype=float)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return {"loglik": float(np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
            "brier": float(np.mean((p - y) ** 2)),
            "answer_agreement": float(np.mean((p > 0.5) == (y > 0.5))),
            "auroc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")}
