"""The D-023 primary family: collect each test's estimate and p-value, apply Holm-Bonferroni."""

from __future__ import annotations

import numpy as np
import pandas as pd


def holm(p: list[float] | np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """(Holm-adjusted p-values, reject) for a family of p-values. A NaN p-value (a test that
    could not be computed) counts as p = 1, so the family size never shrinks (review B3).
    H0 is rejected when the adjusted p <= alpha."""
    p = np.asarray(p, dtype=float)
    p = np.where(np.isfinite(p), p, 1.0)
    adj = np.empty(len(p))
    order = np.argsort(p, kind="stable")
    m, running = len(order), 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj, adj <= alpha


def family_table(rows: list[dict], alpha: float = 0.05) -> pd.DataFrame:
    """rows: dicts with test, claim, estimate, ci_low, ci_high, p (one-sided or TOST)."""
    t = pd.DataFrame(rows)
    t["p_holm"], t["reject_h0"] = holm(t.p.to_numpy(), alpha)
    return t
