"""Prompt-level test of the prototype account of Exp 1 (T-025; exploratory extension of H1).

Sorscher's theory is the average-case analysis of one learner: classify the query by the
nearer of the two class prototypes, each the mean of the m demonstrations shown. The task-level
test (analysis/exp1.py) averages over which demos and query a prompt happened to draw. Here the
learner is run on each prompt's own demos and query, in the neutral representations, and its
margin is compared with the LLM's margin on that prompt.

Margins, all positive = the correct class wins, from neutral reps at one layer:

* `proto_margin`: (x - (p_a + p_b) / 2) . (p_a - p_b) / |p_a - p_b|^2, with p_a, p_b the means
  of the prompt's demos of the query's class a and the other class b. Its sign is the
  prototype learner's answer; it is 0.5 when the query sits on its own prototype.
* `exemplar_margin`: (d_b - d_a) / (d_b + d_a), with d_a, d_b the squared distances to the
  nearest demo of each class (the nearest-neighbour learner).
* `centroid_margin`: as `proto_margin`, but with the centroids of the whole categories (the
  query left out of its own). It ignores which demos were shown: a model that recognises the
  two categories and then classifies by membership would follow this one.

Statistics: Spearman rho with the LLM margin *within m* (as for the primary statistic, D-016)
and *within task* (same pair, direction and m; only the drawn demos and query differ).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from icl_geometry.analysis.exp1 import spearman

MARGINS = ("proto_margin", "exemplar_margin", "centroid_margin")
TASK = ["a", "b", "m"]


def layer_reps(states, row_of: dict[str, int], items: list[str], layer: int) -> np.ndarray:
    """[len(items), d] carrier-mean neutral reps at `layer`, float64."""
    rows = [row_of[i] for i in items]
    return np.asarray(states[rows, :, layer], dtype=np.float64).mean(1)


def _unit_margin(x: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                 eps: float = 1e-12) -> np.ndarray:
    """Position of x along pb -> pa, scaled so the prototypes sit at -1/2 and +1/2. Coinciding
    prototypes (possible with sparse codes) give 0, not NaN (review C5)."""
    diff = pa - pb
    return np.einsum("nd,nd->n", x - (pa + pb) / 2, diff) / (np.einsum("nd,nd->n", diff, diff)
                                                             + eps)


def prompt_margins(df: pd.DataFrame, R: np.ndarray, pos: dict[str, int],
                   category_items: dict[str, list[str]], chunk: int = 2048) -> pd.DataFrame:
    """The three margins for each row of `df` (columns demos, query_item, a, b, m). `R[pos[i]]`
    is item i's rep; `category_items[c]` lists the items whose mean is category c's centroid."""
    out = pd.DataFrame(np.nan, index=df.index, columns=list(MARGINS))
    sums = {c: R[[pos[i] for i in its]].sum(0) for c, its in category_items.items()}
    sizes = {c: len(its) for c, its in category_items.items()}
    member = {c: set(its) for c, its in category_items.items()}
    for m, gm in df.groupby("m"):
        for start in range(0, len(gm), chunk):  # [n, m, d] blocks stay small
            g = gm.iloc[start : start + chunk]
            q = np.array([pos[i] for i in g.query_item])
            A = np.array([[pos[d["item"]] for d in ds if d["category"] == a]
                          for ds, a in zip(g.demos, g.a, strict=True)])
            B = np.array([[pos[d["item"]] for d in ds if d["category"] == b]
                          for ds, b in zip(g.demos, g.b, strict=True)])
            assert A.shape == B.shape == (len(g), m), "demos must hold m items of each class"
            x, Ra, Rb = R[q], R[A], R[B]
            out.loc[g.index, "proto_margin"] = _unit_margin(x, Ra.mean(1), Rb.mean(1))
            da = ((Ra - x[:, None]) ** 2).sum(-1).min(1)
            db = ((Rb - x[:, None]) ** 2).sum(-1).min(1)
            # + eps: the query can coincide with its nearest demo of each class (sparse codes)
            out.loc[g.index, "exemplar_margin"] = (db - da) / (db + da + 1e-12)
            # category centroids; the query is left out of its own category's centroid
            own = np.array([qi in member[a] for qi, a in zip(g.query_item, g.a, strict=True)])
            na = np.array([sizes[a] for a in g.a]) - own
            ca = (np.stack([sums[a] for a in g.a]) - x * own[:, None]) / na[:, None]
            cb = np.stack([sums[b] / sizes[b] for b in g.b])
            out.loc[g.index, "centroid_margin"] = _unit_margin(x, ca, cb)
    return out


def _weighted_mean(rs: list[float], ws: list[int]) -> float:
    return float(np.average(rs, weights=ws)) if rs else float("nan")


def spearman_within_groups(df: pd.DataFrame, x: str, y: str, by: list[str] | str) -> float:
    """Spearman rho within each group, averaged with weights = group size; undefined groups
    (constant x or y, fewer than 3 rows) are skipped."""
    rs, ws = [], []
    for _, g in df.groupby(by):
        r = spearman(g[x], g[y])
        if np.isfinite(r):
            rs.append(r)
            ws.append(len(g))
    return _weighted_mean(rs, ws)


def task_rhos(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """One row per task (a, b, m): the within-task Spearman rho of x and y, and its size. The
    category bootstrap resamples these rows."""
    rows = [{"a": a, "b": b, "m": m, "rho": spearman(g[x], g[y]), "n": len(g)}
            for (a, b, m), g in df.groupby(TASK)]
    return pd.DataFrame(rows, columns=[*TASK, "rho", "n"])


def mean_task_rho(t: pd.DataFrame) -> float:
    t = t[np.isfinite(t.rho)]
    return _weighted_mean(list(t.rho), list(t.n))


def partial_spearman_within(df: pd.DataFrame, x: str, y: str, z: str, by: str = "m") -> float:
    """Spearman partial correlation of x and y given z, within each stratum, size-weighted."""
    rs, ws = [], []
    for _, g in df.groupby(by):
        if len(g) < 4:
            continue
        r = np.corrcoef([rankdata(g[x]), rankdata(g[y]), rankdata(g[z])])
        denom = np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
        if denom > 0 and np.isfinite(denom):
            rs.append(float((r[0, 1] - r[0, 2] * r[1, 2]) / denom))
            ws.append(len(g))
    return _weighted_mean(rs, ws)


def learner_summary(df: pd.DataFrame, margin: str) -> dict[str, float]:
    """Accuracy of the learner whose answer is the sign of `margin`, and how often it gives the
    same answer as the LLM (chance agreement, if the two were independent, for reference)."""
    right = df[margin].to_numpy() > 0
    llm = df.correct.to_numpy().astype(bool)
    p, q = right.mean(), llm.mean()
    return {"learner_accuracy": float(p), "llm_accuracy": float(q),
            "agreement": float((right == llm).mean()),
            "agreement_if_independent": float(p * q + (1 - p) * (1 - q))}
