"""Logistic model of the LLM's answers with clustered uncertainty (D-026 as amended 2026-11-29,
T-100).

    logit P(correct) = b0 + b_snr * SNR_z + order indicators + m + label

fitted by maximum likelihood (statsmodels GLM, binomial). Prompts are not independent: query
items recur across tasks, and categories across dozens of pairs. Two intervals take that into
account:

* pair-clustered standard errors (sandwich, clusters = unordered category pairs), and
* the category bootstrap (the primary interval): categories are drawn with replacement, each
  task weighted by the product of its two categories' counts (`exp1.category_resamples`), and
  the model is refitted on each draw. This also covers the dependence across pairs that share a
  category, which pair clusters do not.

The SNR is a task-level variable and is confounded with category and pair effects, so its
naive (independent-prompt) interval is far too narrow. This replaces the crossed-random-effects
model fitted by variational Bayes (review C4): its posterior intervals came out 1.5 to 3 times
narrower than pair-clustered SEs, and its starting fit did not converge.

Convergence of every fit is reported; bootstrap refits that fail are counted and dropped.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

from icl_geometry.analysis.exp1 import category_resamples
from icl_geometry.analysis.sequence_theory import ORDER_FEATURES, order_features


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns for the model: correct (0/1), snr_z (standardized SNR), the order indicators,
    m and label (categorical), and a, b, pair for the clusters and the bootstrap."""
    out = order_features(df)
    out["correct"] = df.correct.astype(float).to_numpy()
    if "snr" in df:
        out["snr_z"] = ((df.snr - df.snr.mean()) / df.snr.std()).to_numpy()
    out["m"] = df.m.astype(str).to_numpy()
    out["label"] = df.correct_label.str.strip().to_numpy()
    for col in ("a", "b"):
        out[col] = df[col].astype(str).to_numpy()
    out["pair"] = ["|".join(sorted(p)) for p in zip(out.a, out.b, strict=True)]
    return out


def formula(frame: pd.DataFrame, use_snr: bool = True) -> str:
    terms = (["snr_z"] if use_snr else []) + ORDER_FEATURES
    terms += ["C(m)"] if frame.m.nunique() > 1 else []
    terms += ["C(label)"] if frame.label.nunique() > 1 else []
    return "correct ~ " + " + ".join(terms)


def _fit(y: np.ndarray, X: np.ndarray, groups: np.ndarray | None = None):
    model = sm.GLM(y, X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups is None:
            return model.fit()
        return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def fit_clustered_logit(frame: pd.DataFrame, use_snr: bool = True, n_boot: int = 1000,
                        seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """(coefficient table, fit info). Columns: term, estimate, naive_se, cluster_se,
    cluster_ci_low/high (pair clusters), boot_ci_low/high (category bootstrap, the primary
    interval). Info: converged, n_boot_ok, n_boot_failed, n_pairs, n_prompts."""
    y, X = patsy.dmatrices(formula(frame, use_snr), frame, return_type="dataframe")
    names = list(X.columns)
    yv, Xv = y.to_numpy().ravel(), X.to_numpy()
    groups = pd.Series(frame.pair).astype("category").cat.codes.to_numpy()
    res = _fit(yv, Xv, groups)
    naive = _fit(yv, Xv)
    boots, failed = [], 0
    for idx in category_resamples(frame, n_boot, seed):
        r = _fit(yv[idx], Xv[idx])
        if r.converged and np.all(np.isfinite(r.params)):
            boots.append(r.params)
        else:
            failed += 1
    boots = np.array(boots).reshape(-1, len(names))
    z = 1.959964
    tab = pd.DataFrame({"term": names, "estimate": res.params, "naive_se": naive.bse,
                        "cluster_se": res.bse})
    tab["cluster_ci_low"] = tab.estimate - z * tab.cluster_se
    tab["cluster_ci_high"] = tab.estimate + z * tab.cluster_se
    enough = len(boots) >= 20
    tab["boot_ci_low"] = np.percentile(boots, 2.5, axis=0) if enough else np.nan
    tab["boot_ci_high"] = np.percentile(boots, 97.5, axis=0) if enough else np.nan
    info = {"converged": bool(res.converged), "n_boot_ok": len(boots), "n_boot_failed": failed,
            "n_pairs": int(frame.pair.nunique()), "n_prompts": len(frame),
            "formula": formula(frame, use_snr)}
    return tab.reset_index(drop=True), info
