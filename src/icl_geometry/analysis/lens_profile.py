"""Where the sequence prior and the category evidence enter the lens readout (D-038; exploratory).

At the decision position, lens layer l gives a readout margin y_l per prompt: the lens logit of
the correct label minus the incorrect one (`scripts/run_exp1_label_readout.py`). For each m and
layer, y_l is regressed across prompts on the observer's two signals (D-037), both signed toward
the correct label and both computed outside the model:

* Q, the sequence prior: the frozen Dynamic Belief Model's log-odds from the demo labels' order;
* E, the category evidence: the frozen calibrated log-likelihood ratio of the prompt's own demos
  in the items' neutral representations;

with one intercept per correct-label word, because each label word has its own lens offset
(about +/-1.8 logits) that only cancels across the counterbalanced labels:

    y_l = c_label + beta_Q,l Q + beta_E,l E + noise.

Lens logits change scale with depth (the readout divides by rms(J_l h)), so each signal's effect
is standardised within the layer, e_Q,l = beta_Q,l SD(Q~) / SD(y~_l), where ~ is the deviation
from the label word's mean. That is a standardised regression weight: Q and E are uncorrelated
by design (labels and orders are counterbalanced), so it is close to the partial correlation.
The prior outweighs the evidence where D_l = e_Q,l - e_E,l > 0. The model's own output log-odds
go through the same regression as the end point, and the correlation of y~_l with the output's
y~ (`fidelity`) measures how closely the lens tracks the eventual answer at each depth (the
tuned-lens paper's check that a lens converges on the model's output).

Everything is computed from per-task Gram matrices of Z = [label dummies, Q, E, Y], so the
project's category bootstrap (categories drawn with replacement, each prompt of task (a, b)
weighted count(a) * count(b), as `exp1.category_bootstrap`) is a weighted sum of them and
exact. The lens is observational: where a signal is readable is not where it is used, which the
patching results (D-030) test causally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def task_codes(a, b) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directed task (a, b) code per prompt, and per task the indices of a and b among the
    sorted categories. Returns (codes, task_a_index, task_b_index, categories)."""
    a, b = np.asarray(a).astype(str), np.asarray(b).astype(str)
    task = pd.Series([f"{x}\x00{y}" for x, y in zip(a, b, strict=True)]).astype("category")
    codes = task.cat.codes.to_numpy()
    first = pd.Series(codes).drop_duplicates()
    ta, tb = np.empty(len(task.cat.categories), object), np.empty(len(task.cat.categories),
                                                                    object)
    ta[first.to_numpy()], tb[first.to_numpy()] = a[first.index], b[first.index]
    cats = np.array(sorted(set(a) | set(b)))
    return codes, np.searchsorted(cats, ta.astype(str)), np.searchsorted(cats,
                                                                          tb.astype(str)), cats


def task_grams(Z: np.ndarray, codes: np.ndarray, n_task: int) -> np.ndarray:
    """[n_task, p, p]: Z_t' Z_t for the rows of each task."""
    Z = np.asarray(Z, float)
    out = np.zeros((n_task, Z.shape[1], Z.shape[1]))
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_task + 1))
    for t in range(n_task):
        rows = order[bounds[t]:bounds[t + 1]]
        if len(rows):
            out[t] = Z[rows].T @ Z[rows]
    return out


def design_matrix(labels, Q, E, Y) -> tuple[np.ndarray, int]:
    """Z = [one dummy per label word, Q, E, Y columns] and the number of dummies."""
    labels = np.asarray(labels).astype(str)
    words = sorted(set(labels))
    D = np.column_stack([(labels == w).astype(float) for w in words])
    return np.column_stack([D, np.asarray(Q, float), np.asarray(E, float),
                            np.asarray(Y, float)]), len(words)


def profile_from_gram(G: np.ndarray, n_dummies: int) -> dict[str, np.ndarray]:
    """From the Gram matrix of Z = [dummies, Q, E, Y_1..Y_k] (Y_k = the model's output): per Y
    column the weights beta_Q, beta_E, the standardised effects e_Q, e_E, their difference D, the
    share of label-adjusted variance the two signals explain (r2), and the correlation of the
    label-adjusted column with the label-adjusted output (fidelity)."""
    k = n_dummies
    Gdd, Gdr, Grr = G[:k, :k], G[:k, k:], G[k:, k:]
    C = Grr - Gdr.T @ np.linalg.pinv(Gdd) @ Gdr  # within-label-word cross products
    Cxx, Cxy = C[:2, :2], C[:2, 2:]
    cyy = np.diag(C)[2:]
    beta = np.linalg.solve(Cxx, Cxy)  # [2, n_y]
    sy = np.sqrt(np.clip(cyy, 1e-300, None))
    eQ = beta[0] * np.sqrt(Cxx[0, 0]) / sy
    eE = beta[1] * np.sqrt(Cxx[1, 1]) / sy
    r2 = np.einsum("iy,iy->y", beta, Cxy) / np.clip(cyy, 1e-300, None)
    fid = C[2:, -1] / (sy * sy[-1])
    return {"beta_Q": beta[0], "beta_E": beta[1], "e_Q": eQ, "e_E": eE, "D": eQ - eE,
            "r2": r2, "fidelity": fid}


def category_weights(ta: np.ndarray, tb: np.ndarray, n_cats: int, n_boot: int,
                     seed: int = 0) -> np.ndarray:
    """[n_boot, n_task] weights of the category bootstrap: categories drawn with replacement,
    task (a, b) weighted count(a) * count(b) (the draws of `exp1.category_bootstrap`). Draws
    that drop every task are redrawn."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(ta)))
    i = 0
    while i < n_boot:
        c = np.bincount(rng.integers(0, n_cats, n_cats), minlength=n_cats)
        w = c[ta] * c[tb]
        if w.sum() == 0:
            continue
        out[i] = w
        i += 1
    return out


def bootstrap_profiles(grams: np.ndarray, weights: np.ndarray, n_dummies: int
                       ) -> dict[str, np.ndarray]:
    """[n_boot, n_y] draws of every `profile_from_gram` quantity. A draw in which a label word
    has no prompts gives NaN (its dummy column is empty)."""
    draws: dict[str, list] = {}
    for w in weights:
        G = np.tensordot(w, grams, axes=1)
        if np.any(np.diag(G)[:n_dummies] == 0):
            prof = {k: np.full(grams.shape[1] - n_dummies - 2, np.nan) for k in
                    ("beta_Q", "beta_E", "e_Q", "e_E", "D", "r2", "fidelity")}
        else:
            prof = profile_from_gram(G, n_dummies)
        for k, v in prof.items():
            draws.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in draws.items()}


def first_reliable(lo: np.ndarray) -> int | None:
    """Index of the first entry whose lower CI bound is above 0 (None if none is)."""
    idx = np.flatnonzero(np.asarray(lo) > 0)
    return int(idx[0]) if len(idx) else None


def sustained_from(lo: np.ndarray) -> int | None:
    """Index from which every entry (e.g. a lower CI bound) is above 0 to the end (None if the
    last is not)."""
    lo = np.asarray(lo)
    if not len(lo) or not lo[-1] > 0:
        return None
    below = np.flatnonzero(~(lo > 0))
    return int(below[-1] + 1) if len(below) else 0


def half_rise(values: np.ndarray, end: float) -> int | None:
    """Index of the first entry that reaches half of the end value (Halawi et al.'s "critical
    layer", the layer where a gap first reaches half its final value); None if end <= 0 or it is
    never reached."""
    if not np.isfinite(end) or end <= 0:
        return None
    idx = np.flatnonzero(np.asarray(values) >= 0.5 * end)
    return int(idx[0]) if len(idx) else None


def layer_distribution(layers: list[int], idx: list[int | None]) -> dict:
    """Summary of bootstrap draws of a layer index (None = not reached in that draw)."""
    got = np.array([layers[i] for i in idx if i is not None], float)
    out = {"share_not_reached": float(1 - len(got) / len(idx)) if len(idx) else np.nan}
    if len(got):
        out |= {"median": float(np.median(got)), "ci_low": float(np.percentile(got, 2.5)),
                "ci_high": float(np.percentile(got, 97.5))}
    return out
