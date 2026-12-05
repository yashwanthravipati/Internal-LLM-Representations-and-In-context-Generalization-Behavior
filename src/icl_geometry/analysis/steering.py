"""The demo-order direction at the answer position, for the ablation test of D-031.

At m = 2 the model answers by continuing the pattern of the demo labels (T-026, D-023 P2), and
patching shows the order taking over at the answer position around states 12-17 (T-044). If
that signal lies along one direction of the residual stream, removing it there should make the
model answer more from the categories.

For prompts whose label sequence is alternating or blocked, the pattern *implies* a label:
continuing it gives the correct label when the answer continues the pattern and the incorrect
one when it breaks it. The order direction at a state is the mean answer-position state of
prompts whose pattern implies the first label word of their label set minus those whose pattern
implies the second, computed separately for prompts whose correct label is the first and the
second word and then averaged. The average cancels the mean difference between the cells, but
it does not make the direction orthogonal to the correct-label (category) direction, the same
four cells contrasted the other way: late in the network the two can be nearly parallel, and
removing a direction that carries the category would push answers toward chance, which also
shrinks the order effect. So the ablated direction is the order direction with its component
along the correct-label direction removed (the raw cosine is reported). Ablation replaces each
state's projection on the unit direction by a reference mean projection (mean ablation),
leaving the rest of the state unchanged.

The order direction is label-specific ("say the next label of the pattern"): on the real
model the two label sets' directions are nearly orthogonal, so directions are estimated and
ablated per label set (scripts/run_steering.py).

Controls: random directions mean-ablated the same way. Isotropic random directions barely move
a residual state (its variance sits in a few directions), so the main control is random
directions matched to the order direction's projection variance (`matched_random_directions`),
on the same label set's states (where the label-set axis, which dominates the variance late on
and which the margin ignores, has no variance) and orthogonal to the order and correct-label
directions: they move the states as far, just not along the order or the answer. Removing the
correct-label direction itself is a positive control. (2026-12-02 review and smoke test.)
"""

from __future__ import annotations

import numpy as np

from icl_geometry.analysis.exp1 import category_bootstrap  # noqa: F401  (re-export)


def implied_first(pattern_answer, correct_first) -> np.ndarray:
    """Whether continuing the prompt's label pattern gives the first label word of its label
    set. Only defined for alternating or blocked sequences (pattern answer continues/breaks)."""
    pa = np.asarray(pattern_answer)
    cf = np.asarray(correct_first, dtype=bool)
    if not np.isin(pa, ["continues", "breaks"]).all():
        raise ValueError("the implied label needs an alternating or blocked label sequence")
    return np.where(pa == "continues", cf, ~cf)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0:
        raise ValueError("zero direction")
    return v / n


def order_direction(states: np.ndarray, pattern_answer, correct_first) -> dict:
    """Order direction from answer-position states [N, d] (one state index). Every (implied
    label, correct label) cell must have prompts. Returns

    * direction: unit order direction orthogonal to the correct-label direction (ablated);
    * raw_direction, norm: the order contrast before that projection, and its norm;
    * category_direction: unit correct-label direction from the same cells;
    * category_cosine: cosine of the raw order and correct-label directions;
    * mean_proj: mean projection of `states` on `direction`;
    * cell_cosine: cosine of the order contrasts in the two correct-label cells."""
    x = np.asarray(states, dtype=np.float64)
    imp = implied_first(pattern_answer, correct_first)
    cf = np.asarray(correct_first, dtype=bool)
    cell = {}
    for i in (True, False):
        for c in (True, False):
            rows = x[(imp == i) & (cf == c)]
            if not len(rows):
                raise ValueError("every (implied label, correct label) cell needs prompts")
            cell[i, c] = rows.mean(0)
    diffs = [cell[True, c] - cell[False, c] for c in (True, False)]
    d = np.mean(diffs, axis=0)
    norm = float(np.linalg.norm(d))
    if norm == 0:
        raise ValueError("zero order direction")
    raw = d / norm
    cat = _unit(np.mean([cell[i, True] - cell[i, False] for i in (True, False)], axis=0))
    u = _unit(raw - (raw @ cat) * cat)
    return {"direction": u.astype(np.float32), "raw_direction": raw.astype(np.float32),
            "category_direction": cat.astype(np.float32), "norm": norm,
            "category_cosine": float(raw @ cat), "mean_proj": float((x @ u).mean()),
            "n": len(x),
            "cell_cosine": float(diffs[0] @ diffs[1] /
                                 (np.linalg.norm(diffs[0]) * np.linalg.norm(diffs[1]) + 1e-12))}


def stack_nonzero(*vectors: np.ndarray) -> np.ndarray:
    """The non-zero vectors as rows (for `matched_random_directions(exclude=...)`)."""
    return np.stack([v for v in vectors if np.linalg.norm(v) > 0])


def random_directions(d_model: int, k: int, seed: int = 0) -> np.ndarray:
    """[k, d_model] random unit directions (the control for an ablation)."""
    r = np.random.default_rng(seed).standard_normal((k, d_model))
    return (r / np.linalg.norm(r, axis=1, keepdims=True)).astype(np.float32)


def projection_variance(states: np.ndarray, u: np.ndarray) -> float:
    """Variance of the states' projections on the unit direction u: the mean squared distance
    a mean ablation along u moves a state."""
    return float(np.var(np.asarray(states, np.float64) @ np.asarray(u, np.float64)))


def matched_random_directions(states: np.ndarray, target_var: float, k: int,
                              exclude: np.ndarray | None = None, seed: int = 0) -> np.ndarray:
    """[k, d] random unit directions, orthogonal to `exclude`, along which `states` vary as much
    as `target_var` (the order direction's projection variance), so mean-ablating one moves the
    states as far as ablating the order direction does. Residual streams put most of their
    variance in a few directions, so an isotropic random direction barely moves the state and
    is a weak control.

    Each direction draws Gaussian coefficients g on the principal axes of the states (with
    `exclude` projected out) and tilts them by the axis variances: coefficient^2 proportional to
    g^2 lambda^p. Its projection variance, the lambda-mean under those weights, rises
    monotonically with p (p = 0 is an isotropic draw), and p is set by bisection to hit
    `target_var`. If the target is outside the reachable range, the nearest extreme is used
    with a warning."""
    import warnings

    x = np.asarray(states, np.float64)
    x = x - x.mean(0)
    if exclude is not None:
        q, _ = np.linalg.qr(np.atleast_2d(np.asarray(exclude, np.float64)).T)
        x = x - (x @ q) @ q.T
    lam, vec = np.linalg.eigh(x.T @ x / len(x))
    keep = lam > lam.max() * 1e-9
    lam, vec = lam[keep], vec[:, keep]
    loglam = np.log(lam)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        g = rng.standard_normal(len(lam))

        def weights(p, g=g):
            lw = 2 * np.log(np.abs(g) + 1e-300) + p * loglam
            return np.exp(lw - lw.max())

        def var(p):
            w = weights(p)
            return float((w * lam).sum() / w.sum())

        lo, hi = -60.0, 60.0
        if not var(lo) <= target_var <= var(hi):
            warnings.warn(f"target variance {target_var:.4g} outside the reachable range "
                          f"[{var(lo):.4g}, {var(hi):.4g}]; using the nearest extreme",
                          stacklevel=2)
            p = lo if target_var < var(lo) else hi
        else:
            for _ in range(100):
                p = (lo + hi) / 2
                if var(p) < target_var:
                    lo = p
                else:
                    hi = p
        c = np.sign(g) * np.sqrt(weights(p))
        u = vec @ c
        out.append(u / np.linalg.norm(u))
    return np.stack(out).astype(np.float32)


def mean_ablate(h: np.ndarray, u: np.ndarray, mean_proj: float, scale: float = 1.0) -> np.ndarray:
    """h - scale * ((h . u) - mean_proj) u for rows h (u a unit vector)."""
    h = np.asarray(h, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    return (h - scale * np.outer(h @ u - mean_proj, u)).astype(np.float32)
