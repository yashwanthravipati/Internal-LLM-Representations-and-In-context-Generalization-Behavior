"""Jackknife intervals over query items and the equivalence test built on them (T-036, D-023
P3/P4).

The H2 statistics are SNR-type. Resampling query items with replacement duplicates items and
shrinks the within-class spread, so the item bootstrap is biased upward: on the val run a
percentile interval missed its own estimate. Two fixes were checked on simulated SNR statistics
(tests/test_intervals.py and the T-036 log):

* BCa (Efron 1987) corrects mild bias, but with the strong duplicate bias of a high-dimensional
  SNR (96-99% of bootstrap values above the estimate) it reads the extreme tail and returns
  degenerate intervals. Not used.
* The jackknife (leave one query item out) never duplicates an item. Its variance estimate is
  conservative for such non-linear statistics (about 1.5x the true SD in the simulation): the
  intervals are wider, never narrower. Used: estimate +/- z * SE_jack.

Equivalence (two one-sided z-tests with the jackknife SE): theta lies within (-delta, delta)
at level alpha when the (1 - 2 alpha) interval does; p is the larger one-sided p-value, so it
enters a Holm family like any other. With a conservative SE the test is conservative too: it can
miss an equivalence, not invent one.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def jackknife_se(jack: np.ndarray) -> float:
    """sqrt((n - 1) / n * sum (theta_i - mean)^2) over leave-one-unit-out values."""
    jack = np.asarray(jack, dtype=float)
    jack = jack[np.isfinite(jack)]
    n = len(jack)
    if n < 3:
        return float("nan")
    return float(np.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum()))


def jackknife_interval(estimate: float, jack: np.ndarray,
                       level: float = 0.95) -> tuple[float, float]:
    se = jackknife_se(jack)
    z = norm.ppf((1 + level) / 2)
    return float(estimate - z * se), float(estimate + z * se)


def tost_p(estimate: float, se: float, delta: float) -> float:
    """p-value of the equivalence test theta in (-delta, delta) with a normal approximation:
    max of the one-sided p-values for theta <= -delta and theta >= delta."""
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    p_low = norm.sf((estimate + delta) / se)
    p_high = norm.sf((delta - estimate) / se)
    return float(max(p_low, p_high))
