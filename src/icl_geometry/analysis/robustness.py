"""Experiment 2 controls and robustness (T-034; PLAN §10).

Re-evaluates the headline Exp 2 claims on subsets of the prompts (one level of one incidental
variable at a time) and under alternative analysis choices, and classifies each cell:

* Claims (each a number with a null value and a direction):
  - `h2_delta_snr_cued`: mean over (domain, cued attribute, m) groups of
    SNR_cued(main) - SNR_cued(random-label control), averaged over the D-021 query-item window
    (null 0; P4's quantity).
  - `h2_selectivity`: the same for (ΔSNR_cued - ΔSNR_uncued) at the query-item window: the
    shift is specific to the cued attribute (null 0).
  - `h2_decision_selectivity`: ΔSNR_cued - ΔSNR_uncued over the D-021 decision window (null
    0; P3's quantity, review C3).
  - `h3_shift_auroc`: test AUROC of the raw shift score for correctness on incongruent
    main-condition queries (null 0.5). The score's direction is fixed in advance (positive =
    toward the item's cued class), so no model is fitted.
* Variations: levels of label_set, label_map (counterbalancing), order, template_id and m
  that occur in the prompts; alternative neutral representations (D-011: single carriers
  instead of the carrier mean); alternative representation transforms (D-012: drop the top-5
  dimensions by mean |activation|, per-dimension standardization).
* CIs over query items (items are the unit that repeats across prompts): for the H2 claims the
  95% jackknife CI (D-027; the item bootstrap is biased upward for SNR statistics), leaving out
  one of `n_blocks` random blocks of items at a time (a grouped jackknife, to bound the cost);
  for H3 the 95% percentile item bootstrap.

Cell rules (`classify_cell`):
* `n/a`: estimate or CI not finite, or fewer than `min_n` prompts in the subset.
* `holds`: point estimate on the reference side of the null and the CI excludes the null.
* `weakens`: the CI includes the null (whatever the side of the point estimate; the cell text
  shows the estimate).
* `fails`: a significant reversal, i.e. the CI excludes the null on the opposite side.
The reference side is the side of the full-data estimate when its CI excludes the null (so a
significant reversal of the hypothesis is the claim being tested for robustness), else the
hypothesized direction (+1 for all three claims): with a null full-data result, subsets are
checked against the hypothesis, not against the sign of noise.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from icl_geometry.analysis.exp2 import attr_values, shift_feature_from
from icl_geometry.analysis.intervals import jackknife_se, tost_p
from icl_geometry.analysis.prediction import _group_bootstrap
from icl_geometry.geometry.shift import snr_partition

VARIATION_COLUMNS = ("label_set", "label_map", "order", "template_id", "m")
CLAIMS = {"h2_delta_snr_cued": 0.0, "h2_selectivity": 0.0, "h2_decision_selectivity": 0.0,
          "h3_shift_auroc": 0.5}
MIN_GROUP = 8  # prompts per condition per group, as in analysis.exp2.layer_profile


def classify_cell(estimate: float, ci_low: float, ci_high: float, null: float,
                  ref_sign: int, n: int | None = None, min_n: int = 0) -> str:
    """holds / weakens / fails / n/a (rules in the module docstring)."""
    if n is not None and n < min_n:
        return "n/a"
    if not all(np.isfinite(v) for v in (estimate, ci_low, ci_high)):
        return "n/a"
    if ci_low > null:
        return "holds" if ref_sign > 0 else "fails"
    if ci_high < null:
        return "holds" if ref_sign < 0 else "fails"
    return "weakens"


# ---------------------------------------------------------------------------
# H2: ΔSNR relative to the random-label control
# ---------------------------------------------------------------------------


def _group_delta(X: np.ndarray, meta: pd.DataFrame) -> tuple[float, float] | None:
    """(ΔSNR_cued, ΔSNR_uncued) for one (domain, cued_attr, m) group, rows aligned with X."""
    main = (meta.condition == "main").to_numpy()
    ctrl = (meta.condition == "random_label").to_numpy()
    if main.sum() < MIN_GROUP or ctrl.sum() < MIN_GROUP:
        return None
    yc, yu = attr_values(meta, "cued_attr"), attr_values(meta, "uncued_attr")
    m = float(meta.m.iloc[0])
    out = []
    for y in (yc, yu):
        for rows in (y[main], y[ctrl]):  # two classes with >= 2 samples each
            _, counts = np.unique(rows, return_counts=True)
            if len(counts) != 2 or counts.min() < 2:
                return None
        out.append(snr_partition(X[main], y[main], m) - snr_partition(X[ctrl], y[ctrl], m))
    return out[0], out[1]


def h2_claims(X: np.ndarray, meta: pd.DataFrame,
              group_cols=("domain", "cued_attr", "m")) -> dict[str, float]:
    """Mean over groups of ΔSNR_cued, of ΔSNR_uncued and of (ΔSNR_cued - ΔSNR_uncued). X rows
    align with meta rows (positional); only main and random_label rows are used."""
    cued, uncued, sel = [], [], []
    meta = meta.reset_index(drop=True)
    for _, g in meta.groupby(list(group_cols)):
        d = _group_delta(X[g.index.to_numpy()], g)
        if d is not None:
            cued.append(d[0])
            uncued.append(d[1])
            sel.append(d[0] - d[1])
    nan = float("nan")
    return {"h2_delta_snr_cued": float(np.mean(cued)) if cued else nan,
            "h2_delta_snr_uncued": float(np.mean(uncued)) if uncued else nan,
            "h2_selectivity": float(np.mean(sel)) if sel else nan, "n_groups": len(cued)}


# Columns that identify a main prompt's random-label twin: the same query and demo items in the
# same order, differing only in the demo labels (prompts.generate_exp2).
TWIN_COLS = ("domain", "cued_attr", "m", "label_set", "label_map", "demo_set", "order",
             "query_item")


def twin_pairs(meta: pd.DataFrame) -> np.ndarray:
    """[n_pairs, 2] positional rows (main, random_label) of twin prompts (TWIN_COLS that are
    present). Rows without a twin are left out. Raises if a key holds two prompts of one
    condition, i.e. the columns do not identify twins."""
    cols = [c for c in TWIN_COLS if c in meta]
    d = pd.DataFrame({"key": meta.groupby(cols, sort=False, dropna=False).ngroup().to_numpy(),
                      "cond": meta.condition.to_numpy(), "pos": np.arange(len(meta))})
    d = d[d.cond.isin(["main", "random_label"])]
    if d.duplicated(["key", "cond"]).any():
        raise ValueError(f"{cols} do not identify main/random-label twins")
    w = d.pivot(index="key", columns="cond", values="pos").dropna()
    if not {"main", "random_label"} <= set(w.columns):
        return np.empty((0, 2), dtype=int)
    return w[["main", "random_label"]].to_numpy(dtype=int)


def _permuted_conditions(cond: np.ndarray, rng: np.random.Generator, null: str,
                         groups: list[np.ndarray], pairs: np.ndarray | None) -> np.ndarray:
    """One draw of the condition labels under the null. `twin` (review B1): each twin pair
    swaps its main and random-label labels with probability 1/2, so item, demo and order effects
    stay paired as in the observed statistic. `group`: labels shuffled within each group (the
    pre-2026-11-29 null, which ignores the pairing and is too wide)."""
    c = cond.copy()
    if null == "twin":
        flip = pairs[rng.random(len(pairs)) < 0.5]
        c[flip[:, 0]], c[flip[:, 1]] = cond[flip[:, 1]], cond[flip[:, 0]]
    elif null == "group":
        for idx in groups:
            c[idx] = rng.permutation(cond[idx])
    else:
        raise ValueError(f"unknown null {null!r}")
    return c


def _null_setup(meta: pd.DataFrame, null: str, group_cols):
    groups = [g.index.to_numpy() for _, g in meta.groupby(list(group_cols))]
    pairs = None
    if null == "twin":
        pairs = twin_pairs(meta)
        if not len(pairs):
            raise ValueError("no main/random-label twins to swap; use null='group'")
    return groups, pairs


def delta_snr_permutation_null(X: np.ndarray, meta: pd.DataFrame, n_perm: int = 2000,
                               seed: int = 0, group_cols=("domain", "cued_attr", "m"),
                               null: str = "twin") -> np.ndarray:
    """Null distribution of `h2_claims(...)['h2_delta_snr_cued']` (see `_permuted_conditions`
    for the two nulls)."""
    rng = np.random.default_rng(seed)
    meta = meta.reset_index(drop=True)
    keep = meta.condition.isin(["main", "random_label"]).to_numpy()
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    groups, pairs = _null_setup(meta, null, group_cols)
    cond = meta.condition.to_numpy()
    out = np.empty(n_perm)
    for k in range(n_perm):
        c = _permuted_conditions(cond, rng, null, groups, pairs)
        out[k] = h2_claims(X, meta.assign(condition=c), group_cols)["h2_delta_snr_cued"]
    return out


def h2_bootstrap(X: np.ndarray, meta: pd.DataFrame, n_boot: int = 200, seed: int = 0,
                 group_cols=("domain", "cued_attr", "m")) -> pd.DataFrame:
    """Point estimates and 95% CIs of the H2 claims, resampling query items."""
    meta = meta.reset_index(drop=True)
    point = h2_claims(X, meta, group_cols)
    boots = {k: [] for k in ("h2_delta_snr_cued", "h2_selectivity")}
    for idx in _group_bootstrap(meta.query_item.to_numpy(), n_boot, seed):
        b = h2_claims(X[idx], meta.iloc[idx].reset_index(drop=True), group_cols)
        for k in boots:
            if np.isfinite(b[k]):
                boots[k].append(b[k])
    return _ci_frame(point, boots, n=len(meta))


H2_CLAIMS = ("h2_delta_snr_cued", "h2_delta_snr_uncued", "h2_selectivity")


def reduce_to_group_spans(X: np.ndarray, meta: pd.DataFrame,
                          group_cols=("domain", "cued_attr", "m")) -> np.ndarray:
    """Exact dimension reduction for statistics computed within groups (`h2_claims`).

    Every quantity in Eq. 1 (centroids, radii, axes, overlaps, subspace angles) is a function
    of distances and inner products among a group's rows, which do not change when the rows are
    written in an orthonormal basis of the space they span. With X_g = rows of one group
    (n x d, n < d), the reduced QR of X_g.T = Q R gives X_g Q = R.T, an n x n matrix with the
    same geometry. Each group gets its own basis, so rows of different groups must never be
    compared after this (h2_claims never does). Groups smaller than the widest one are padded
    with zero columns, which are constant and change nothing. Rows of `meta` align with X."""
    meta = meta.reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in meta.groupby(list(group_cols))]
    k = min(X.shape[1], max(len(i) for i in groups))
    out = np.zeros((len(X), k))
    for idx in groups:
        z = np.linalg.qr(np.asarray(X[idx], dtype=np.float64).T, mode="r").T
        out[idx, : z.shape[1]] = z
    return out


def residualize_within(X: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """X minus the mean of the rows that share its code."""
    sums = np.zeros((codes.max() + 1, X.shape[1]))
    np.add.at(sums, codes, X)
    return X - (sums / np.bincount(codes)[:, None])[codes]


def _claims_over_layers(Xs: list[np.ndarray], meta: pd.DataFrame, idx: np.ndarray | None,
                        condition: np.ndarray | None, group_cols,
                        residualize: str | None = None) -> dict[str, float]:
    """H2 claims averaged over the layers in Xs, on the rows `idx` (a bootstrap resample) or
    with the condition column replaced (a permutation). With `residualize` (a column, e.g. the
    model's predicted label), each row first has the mean of its (group, condition, value)
    subtracted, so that only structure beyond that column is measured."""
    if idx is not None:
        meta = meta.iloc[idx].reset_index(drop=True)
    if condition is not None:
        meta = meta.assign(condition=condition)
    codes = None
    if residualize is not None:
        codes = meta.groupby([*group_cols, "condition", residualize], sort=False).ngroup()
        codes = codes.to_numpy()

    def prep(X):
        X = X if idx is None else X[idx]
        return X if codes is None else residualize_within(X, codes)

    per = [h2_claims(prep(X), meta, group_cols) for X in Xs]
    return {k: float(np.mean([p[k] for p in per])) for k in H2_CLAIMS}


def _claims_batch(Xs, meta, jobs, group_cols, tag: int,
                  residualize: str | None = None) -> tuple[int, list[dict[str, float]]]:
    with threadpool_limits(1):  # one BLAS thread per worker, whatever the inherited env says
        return tag, [_claims_over_layers(Xs, meta, idx, cond, group_cols, residualize)
                     for idx, cond in jobs]


# BLAS/OpenMP thread variables. joblib's inner_max_num_threads does not override a value the
# parent already set, and the Modal runner sets them to the reserved cores for the main process,
# so every loky worker started a 16-thread OpenBLAS pool on 16 cores: the H2 workers ran 30-100x
# slower than one evaluation in the main process (2026-11-30). Workers are started with 1.
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def h2_window(Xs: list[np.ndarray], meta: pd.DataFrame, n_boot: int = 200, n_perm: int = 2000,
              seed: int = 0, group_cols=("domain", "cued_attr", "m"),
              n_jobs: int = -1, verbose: bool = False,
              residualize: str | None = None, jackknife: bool = True,
              equivalence_delta: float | None = None, null: str = "twin") -> pd.DataFrame:
    """H2 claims for a window of layers at one position. Xs holds one [n_prompts, d] array per
    layer, rows aligned with `meta`. The statistic is the mean over the window's layers of the
    mean over groups of ΔSNR_cued, and of ΔSNR_cued - ΔSNR_uncued, both against the
    random-label control.

    * 95% CI: bootstrap over query items (the same resample at every layer); biased upward
      for these SNR-type statistics (T-036), kept for comparison.
    * Jackknife 95% CI (T-036, the reported interval): leave one query item out;
      estimate +/- 1.96 SE (analysis/intervals.py). With `equivalence_delta`, `tost_p` is the
      equivalence test of ΔSNR_cued within +/- delta (D-023 P4).
    * 90% jackknife CI (`jack90_*`): the interval D-023 P4's rule refers to.
    * Permutation null (the same draw at every layer): by default each main prompt and its
      random-label twin swap labels with probability 1/2 (`null="twin"`, review B1), which
      keeps the pairing the observed statistic has; `null="group"` shuffles labels within
      groups. `perm_p` is one-sided, (1 + #{null >= estimate}) / (1 + n_perm).

    States are first reduced to each group's span (`reduce_to_group_spans`, exact), and the
    resamples are split into a few batches per worker. `verbose` prints the time of one
    evaluation and the progress of the batches. `residualize`: see `_claims_over_layers`."""
    meta = meta.reset_index(drop=True)
    keep = meta.condition.isin(["main", "random_label"]).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    Xs = [reduce_to_group_spans(np.asarray(X[keep]), meta, group_cols) for X in Xs]
    t0 = time.time()
    point = _claims_over_layers(Xs, meta, None, None, group_cols, residualize)
    if verbose:
        print(f"  one evaluation ({len(Xs)} layers): {time.time() - t0:.2f} s; "
              f"{n_boot + n_perm} resamples to go", flush=True)
    rng = np.random.default_rng(seed)
    groups, pairs = _null_setup(meta, null, group_cols) if n_perm else ([], None)
    cond = meta.condition.to_numpy()
    jobs = [(idx, None) for idx in _group_bootstrap(meta.query_item.to_numpy(), n_boot, seed)]
    for _ in range(n_perm):
        jobs.append((None, _permuted_conditions(cond, rng, null, groups, pairs)))
    items = meta.query_item.to_numpy()
    jack_items = np.unique(items) if jackknife else np.array([])
    for it in jack_items:
        jobs.append((np.flatnonzero(items != it), None))
    n_workers = max(1, min(effective_n_jobs(n_jobs), len(jobs)))
    n_batches = min(len(jobs), 2 * n_workers)
    batches = [jobs[i::n_batches] for i in range(n_batches)]
    res = [None] * len(jobs)
    t0, done = time.time(), 0
    # One BLAS thread per worker: without this, n_jobs workers each start a full thread pool
    # and the container's CPUs are oversubscribed many times over. max_nbytes=None sends the
    # (group-span reduced, ~0.1 GB) arrays to the workers in memory instead of as memmaps:
    # under Modal's gVisor sandbox the memmapped path ran >100x slower than one evaluation in
    # the main process (2026-11-30: no batch done in 2.7 h; ~10 min expected).
    saved = {v: os.environ.get(v) for v in _THREAD_VARS}
    os.environ.update({v: "1" for v in _THREAD_VARS})  # inherited by the workers at spawn
    try:
        with Parallel(n_jobs=n_workers, backend="loky", inner_max_num_threads=1,
                      max_nbytes=None, return_as="generator_unordered") as pool:
            for tag, b in pool(delayed(_claims_batch)(Xs, meta, batch, group_cols, i,
                                                      residualize)
                               for i, batch in enumerate(batches)):
                res[tag::n_batches] = b
                done += len(b)
                if verbose:
                    print(f"  {done}/{len(jobs)} resamples, {time.time() - t0:.0f} s",
                          flush=True)
    finally:
        for v, val in saved.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
    boots, nulls = res[:n_boot], res[n_boot:n_boot + n_perm]
    jacks = res[n_boot + n_perm:]
    rows = []
    for k in H2_CLAIMS:
        b = np.array([x[k] for x in boots if np.isfinite(x[k])])
        n = np.array([x[k] for x in nulls if np.isfinite(x[k])])
        j = np.array([x[k] for x in jacks])
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) >= 20 else (np.nan, np.nan)
        se = jackknife_se(j) if len(j) else np.nan
        jlo, jhi = (point[k] - 1.959964 * se, point[k] + 1.959964 * se)
        rows.append({"claim": k, "estimate": point[k], "ci_low": float(lo),
                     "ci_high": float(hi), "jack_se": se, "jack_ci_low": float(jlo),
                     "jack_ci_high": float(jhi), "jack90_ci_low": point[k] - 1.644854 * se,
                     "jack90_ci_high": point[k] + 1.644854 * se,
                     "tost_p": (tost_p(point[k], se, equivalence_delta)
                                if equivalence_delta is not None and k == "h2_delta_snr_cued"
                                else np.nan),
                     "null_95": float(np.percentile(n, 95)) if len(n) else np.nan,
                     "perm_p": (float((np.sum(n >= point[k]) + 1) / (len(n) + 1)) if len(n)
                                else np.nan),
                     "null": null if n_perm else "none",
                     "n_twins": 0 if pairs is None else len(pairs),
                     # main / random-label rows outside any twin pair keep their label in
                     # every permutation; the confirmatory runner requires 0 (second review)
                     "n_unpaired": (0 if pairs is None
                                    else int(len(meta) - 2 * len(pairs))),
                     "n_boot": len(b), "n_perm": len(n), "n_jack": len(j),
                     "n_layers": len(Xs)})
    return pd.DataFrame(rows)


def h2_jackknife(Xs: list[np.ndarray], meta: pd.DataFrame,
                 group_cols=("domain", "cued_attr", "m"), n_blocks: int | None = 20,
                 seed: int = 0) -> pd.DataFrame:
    """`h2_delta_snr_cued` and `h2_selectivity` averaged over the layers in Xs (one array per
    layer, rows aligned with meta), with 95% jackknife CIs over query items: leave one item out
    (estimate +/- 1.96 SE, as D-027), or one of `n_blocks` random blocks of items (grouped
    jackknife: the same SE formula with the number of blocks G as n, and a t(G - 1) quantile,
    about 6% wider than 1.96 at G = 20)."""
    meta = meta.reset_index(drop=True)
    keep = meta.condition.isin(["main", "random_label"]).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    Xr = [reduce_to_group_spans(np.asarray(X[keep]), meta, group_cols) for X in Xs]
    point = _claims_over_layers(Xr, meta, None, None, group_cols)
    items = meta.query_item.to_numpy()
    uniq = np.unique(items)
    if n_blocks and len(uniq) > n_blocks:
        block_of = dict(zip(uniq, np.random.default_rng(seed).permutation(len(uniq)) % n_blocks,
                            strict=True))
    else:
        block_of = {it: i for i, it in enumerate(uniq)}
    blocks = np.array([block_of[i] for i in items])
    jacks = [_claims_over_layers(Xr, meta, np.flatnonzero(blocks != b), None, group_cols)
             for b in np.unique(blocks)]
    grouped = len(jacks) < len(uniq)
    q = float(student_t.ppf(0.975, len(jacks) - 1)) if grouped else 1.959964
    rows = []
    for k in ("h2_delta_snr_cued", "h2_selectivity"):
        se = jackknife_se(np.array([j[k] for j in jacks]))
        rows.append({"claim": k, "estimate": point[k], "ci_low": point[k] - q * se,
                     "ci_high": point[k] + q * se, "n": len(meta)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# H3: shift score predicts correctness on incongruent queries
# ---------------------------------------------------------------------------


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def h3_bootstrap(df: pd.DataFrame, score: np.ndarray, n_boot: int = 200,
                 seed: int = 0) -> pd.DataFrame:
    """AUROC of `score` for `correct` on main-condition incongruent rows of df (positional
    alignment), with a 95% CI over query items."""
    sel = ((df.condition == "main") & ~df.congruent.astype(bool)).to_numpy()
    sub = df[sel].reset_index(drop=True)
    y, s = sub.correct.astype(int).to_numpy(), np.asarray(score)[sel]
    point = {"h3_shift_auroc": _auroc(y, s)}
    boots = {"h3_shift_auroc": []}
    if len(sub):
        for idx in _group_bootstrap(sub.query_item.to_numpy(), n_boot, seed):
            b = _auroc(y[idx], s[idx])
            if np.isfinite(b):
                boots["h3_shift_auroc"].append(b)
    return _ci_frame(point, boots, n=len(sub))


def _ci_frame(point: dict, boots: dict[str, list], n: int) -> pd.DataFrame:
    rows = []
    for k, vals in boots.items():
        lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) >= 20 else (np.nan, np.nan))
        rows.append({"claim": k, "estimate": point[k], "ci_low": float(lo),
                     "ci_high": float(hi), "n": n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Alternative analysis choices (D-011, D-012)
# ---------------------------------------------------------------------------


def transform_variants(X_ref: np.ndarray, k_drop: int = 5) -> dict[str, Callable]:
    """D-012 alternatives, with statistics estimated on `X_ref` (e.g. val main-condition
    reps at the layer): identity (primary), drop the top-k dimensions by mean |activation|,
    per-dimension standardization."""
    X_ref = np.asarray(X_ref, dtype=np.float64)
    top = np.argsort(-np.abs(X_ref).mean(0))[:k_drop]
    keep = np.setdiff1d(np.arange(X_ref.shape[1]), top)
    mu, sd = X_ref.mean(0), X_ref.std(0) + 1e-8
    return {"raw": lambda X: X,
            f"drop_top{k_drop}_dims": lambda X: X[:, keep],
            "standardized": lambda X: (X - mu) / sd}


def neutral_variants(df: pd.DataFrame, neutral, row_of, state: int) -> dict[str, np.ndarray]:
    """D-011 alternatives for the neutral rep of each row's query item at `state`: the carrier
    mean (primary) and each single carrier."""
    rows = np.array([row_of[i] for i in df.query_item])
    per = np.asarray(neutral[rows, :, state], dtype=np.float64)  # [n, carriers, d]
    out = {"carrier_mean": per.mean(1)}
    for c in range(per.shape[1]):
        out[f"carrier_{c}"] = per[:, c]
    return out


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def robustness_table(df: pd.DataFrame, X_h2, X_h3: np.ndarray,
                     Xn_h3: np.ndarray, fit_mask: np.ndarray, eval_mask: np.ndarray,
                     neutral_alts: dict[str, np.ndarray] | None = None,
                     transforms: Callable[[np.ndarray], dict[str, Callable]] | None = None,
                     variation_cols=VARIATION_COLUMNS, n_boot: int = 200, seed: int = 0,
                     min_n: int = 16, X_dec=None, n_blocks: int | None = 20) -> pd.DataFrame:
    """Long table: one row per (claim, variation, level) with estimate, CI, n and cell.

    df: prompt table (positional rows) with a `cued_value` column. X_h2: in-context
    `query_item` reps over the query-item window (a list, one array per layer, or one array);
    X_dec: `decision` reps over the decision window (optional; gives h2_decision_selectivity);
    X_h3 / Xn_h3: in-context and neutral reps at the H3 layer. Shift axes are fit on `fit_mask`
    rows (val); claims are evaluated on `eval_mask` rows (test). Prompt-subset variations
    restrict evaluation rows only; analysis variations (neutral_alts, transforms) recompute the
    inputs and refit the axes.

    `transforms(X_ref) -> {name: f}` fits the D-012 alternatives on reference rows (val
    main-condition rows) of one layer, e.g. `transform_variants`. Each layer gets its own fit
    (second review: one fit at the H3 layer was applied to every H2 layer); the neutral reps at
    the H3 layer use the H3 layer's fit, so in-context and neutral reps stay in one space.
    """
    df = df.reset_index(drop=True)
    fit_mask, eval_mask = np.asarray(fit_mask, bool), np.asarray(eval_mask, bool)
    X_h2 = X_h2 if isinstance(X_h2, list) else [X_h2]
    X_dec = None if X_dec is None else (X_dec if isinstance(X_dec, list) else [X_dec])
    ref = fit_mask & (df.condition == "main").to_numpy()

    def evaluate(mask, Xq, Xd, Xb, Xn):
        score = shift_feature_from(df, Xb, Xn, fit_mask)
        sub = df[mask].reset_index(drop=True)
        parts = [h2_jackknife([X[mask] for X in Xq], sub, n_blocks=n_blocks, seed=seed)]
        if Xd is not None:
            d = h2_jackknife([X[mask] for X in Xd], sub, n_blocks=n_blocks, seed=seed)
            parts.append(d[d.claim == "h2_selectivity"].assign(claim="h2_decision_selectivity"))
        parts.append(h3_bootstrap(sub, score[mask], n_boot, seed))
        return pd.concat(parts, ignore_index=True)

    def each(name, Xs):  # transform `name` fitted on each layer's own reference rows
        return None if Xs is None else [transforms(X[ref])[name](X) for X in Xs]

    frames = []
    full = evaluate(eval_mask, X_h2, X_dec, X_h3, Xn_h3).assign(variation="all", level="all")
    frames.append(full)
    for col in variation_cols:
        if col not in df or df.loc[eval_mask, col].nunique() < 2:
            continue
        for level in sorted(df.loc[eval_mask, col].unique(), key=str):
            mask = eval_mask & (df[col] == level).to_numpy()
            frames.append(evaluate(mask, X_h2, X_dec, X_h3, Xn_h3)
                          .assign(variation=col, level=str(level)))
    for name, Xn in (neutral_alts or {}).items():  # only H3 uses the neutral reps
        score = shift_feature_from(df, X_h3, Xn, fit_mask)
        sub = df[eval_mask].reset_index(drop=True)
        frames.append(h3_bootstrap(sub, score[eval_mask], n_boot, seed)
                      .assign(variation="neutral", level=name))
    h3_fits = transforms(X_h3[ref]) if transforms is not None else {}
    for name, f in h3_fits.items():
        frames.append(evaluate(eval_mask, each(name, X_h2), each(name, X_dec), f(X_h3),
                               f(Xn_h3)).assign(variation="transform", level=name))
    out = pd.concat(frames, ignore_index=True)

    ref = {}
    for r in full.itertuples():
        null = CLAIMS[r.claim]
        significant = np.isfinite(r.ci_low) and (r.ci_low > null or r.ci_high < null)
        ref[r.claim] = int(np.sign(r.estimate - null)) if significant else 1
    out["ref_sign"] = out.claim.map(ref)
    out["cell"] = [classify_cell(r.estimate, r.ci_low, r.ci_high, CLAIMS[r.claim], r.ref_sign,
                                 n=r.n, min_n=min_n) for r in out.itertuples()]
    return out[["claim", "variation", "level", "estimate", "ci_low", "ci_high", "n",
                "ref_sign", "cell"]]


def pivot_cells(table: pd.DataFrame) -> pd.DataFrame:
    """Wide view for the report: rows = claims, columns = variation=level, cells = verdict
    with the estimate."""
    t = table.assign(column=table.variation + "=" + table.level.astype(str),
                     text=[f"{c} ({e:.3f})" if np.isfinite(e) else c
                           for c, e in zip(table.cell, table.estimate, strict=True)])
    order = list(dict.fromkeys(t.column))
    wide = t.pivot(index="claim", columns="column", values="text").reindex(columns=order)
    return wide.fillna("not run")
