"""Experiment 1: does Sorscher-theory error from neutral representations predict LLM few-shot
error across tasks (category pair x direction x m)? (T-024; PLAN §6.9 item 1; D-016.)

A *task* is (a, b, m): test examples of category a against category b with m demos per
category. LLM error = mean error on prompts whose query is from a. Theory error = H(SNR_a)
from the neutral-representation manifolds of a and b at a given layer. Prototype error = Monte
Carlo nearest-prototype learner on the same manifolds.

Statistics (D-016):

* Primary: Spearman rho across tasks *within* each m, averaged over m (weights = tasks per m).
  Theory and LLM error both fall with m, so a rho pooled over m mostly measures m itself.
* The layer is selected on the val split and reported on test. CIs come from a bootstrap over
  *categories* (tasks share categories); the null permutes LLM errors across tasks within m.
* Noise ceiling: split-half reliability of the task-level LLM error. No predictor can exceed
  rho = sqrt(reliability).
* Absolute agreement: MAE between theory and LLM error, and the single SNR gain alpha in
  LLM error ~ H(alpha * SNR) (alpha = 1: the LLM errs like the prototype learner).
* Baselines: held-out R^2 gain of theory error over m + relatedness + word frequency + token
  count; per-direction learning-curve slopes test the m-dependence pair by pair.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import norm, spearmanr

from icl_geometry import io
from icl_geometry.geometry.prototype import prototype_error
from icl_geometry.geometry.sorscher import manifold_stats, pair_terms, snr_from_terms

ERROR_MEASURES = ("error", "error_cal", "soft_error", "soft_error_cal")
FEATURES = ("zipf_query", "zipf_demos", "n_tokens_query")


# ---------------------------------------------------------------------------
# LLM behavior per task
# ---------------------------------------------------------------------------


def prompt_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Per-prompt error measures. `soft_error` = p(incorrect) / (p(correct) + p(incorrect))
    = sigmoid(-margin), the model's own probability of the wrong label: a continuous version
    of the 0/1 `error` with much less sampling noise per prompt."""
    df = df.copy()
    df["error"] = 1.0 - df.correct.astype(float)
    df["soft_error"] = expit(-df.margin)
    if "correct_calibrated" in df:
        df["error_cal"] = 1.0 - df.correct_calibrated.astype(float)
    if "margin_calibrated" in df:
        df["soft_error_cal"] = expit(-df.margin_calibrated)
    return df


def item_features(model: str, bank: str = "categories") -> pd.DataFrame:
    """Per (item, template): Zipf word frequency (wordfreq, English) and token count, for the
    task-level baselines. Token counts come from data/items/token_info_<model>.parquet (T-012)."""
    from wordfreq import zipf_frequency

    path = io.REPO_ROOT / "data" / "items" / f"token_info_{io.model_short_name(model)}.parquet"
    t = pd.read_parquet(path, columns=["bank", "item", "template", "n_tokens"])
    t = t[t.bank == bank].drop(columns="bank").reset_index(drop=True)
    zipf = {it: zipf_frequency(it, "en") for it in t.item.unique()}
    t["zipf"] = t.item.map(zipf)
    return t


def _merged(prompts: pd.DataFrame, behavior: pd.DataFrame) -> pd.DataFrame:
    df = prompt_measures(behavior.merge(prompts, on="prompt_id"))
    df["a"] = df.query_attrs.map(lambda q: q["category"])
    df["b"] = [p[1] if p[0] == a else p[0] for p, a in zip(df.category_pair, df.a, strict=True)]
    return df


def _prompt_features(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    zipf = features.drop_duplicates("item").set_index("item").zipf
    ntok = features.set_index(["item", "template"]).n_tokens
    return pd.DataFrame({
        "zipf_query": df.query_item.map(zipf),
        "zipf_demos": [np.mean([zipf.get(d["item"], np.nan) for d in ds]) for ds in df.demos],
        "n_tokens_query": [ntok.get((q, t), np.nan)
                           for q, t in zip(df.query_item, df.template_id, strict=True)],
    }, index=df.index)


def llm_task_errors(prompts: pd.DataFrame, behavior: pd.DataFrame,
                    features: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (a, b, m): every available error measure (ERROR_MEASURES), mean margin and
    label mass, n prompts, relatedness and, given `item_features`, the mean query/demo word
    frequency and query token count of the task's prompts."""
    df = _merged(prompts, behavior)
    cols = [c for c in ERROR_MEASURES if c in df] + ["margin", "label_mass"]
    if features is not None:
        df = df.join(_prompt_features(df, features))
        cols += list(FEATURES)
    g = df.groupby(["a", "b", "m"])
    out = g[cols].mean()
    out["n"] = g.size()
    out["related"] = g.related.first()
    return out.reset_index()


def spearman_brown(r: float, k: float) -> float:
    """Reliability of a mean over k times as many observations."""
    return float(k * r / (1 + (k - 1) * r))


def split_half_reliability(prompts: pd.DataFrame, behavior: pd.DataFrame,
                           measure: str) -> dict:
    """Noise ceiling of the task-level LLM error. Halves = even vs odd demo sets (each half holds
    both label maps); task means per half; Spearman rho between the halves within m, averaged
    like the primary statistic; Spearman-Brown corrected to the full prompt count. A noiseless
    predictor reaches at most rho = sqrt(reliability)."""
    return split_half_frame(_merged(prompts, behavior), measure)


def split_half_frame(df: pd.DataFrame, measure: str) -> dict:
    """split_half_reliability on prompt rows already merged with behavior (columns a, b, m,
    demo_set and `measure`), e.g. after an adjustment of the measure."""
    df = df.assign(half=df.demo_set % 2)
    nan = float("nan")
    if df.half.nunique() < 2:
        return {"split_half": nan, "reliability": nan, "rho_ceiling": nan,
                "reliability_2x_prompts": nan, "split_half_by_m": {}}
    h = (df.groupby(["a", "b", "m", "half"])[measure].mean().unstack("half")
         .rename(columns={0: "h0", 1: "h1"}).dropna().reset_index())
    r = spearman_within(h, "h0", "h1")
    rel = spearman_brown(r, 2)
    return {"split_half": r, "reliability": rel, "rho_ceiling": float(np.sqrt(max(rel, 0.0))),
            "reliability_2x_prompts": spearman_brown(r, 4),
            "split_half_by_m": {int(m): spearman(g.h0, g.h1) for m, g in h.groupby("m")},
            "prompts_per_task": float(df.groupby(["a", "b", "m"]).size().median())}


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------


def theory_table(reps: dict[str, np.ndarray], tasks: pd.DataFrame, full: bool = True,
                 n_draws: int = 0, seed: int = 0) -> pd.DataFrame:
    """Theory (and optionally Monte Carlo prototype) error for each task row (a, b, m) given
    per-category representation matrices reps[c] = [P_c, d] at one layer."""
    stats = {c: manifold_stats(X) for c, X in reps.items()}
    rows = []
    cache: dict[tuple[str, str], dict] = {}
    for t in tasks.itertuples(index=False):
        key = (t.a, t.b)
        if key not in cache:
            cache[key] = pair_terms(stats[t.a], stats[t.b])
        terms = cache[key]
        out = snr_from_terms(terms, t.m, full=full)
        row = {"a": t.a, "b": t.b, "m": t.m, "snr": float(out["snr"]),
               "theory_error": float(out["error"]), "signal": terms["signal"],
               "bias": float(out["bias"]), "D_a": terms["D_a"],
               "overlap_a": terms["overlap_a"], "P_a": terms["P_a"],
               "centroid_dist2": terms["signal"] * stats[t.a].total_var}
        if n_draws:
            ea, _ = prototype_error(reps[t.a], reps[t.b], int(t.m), n_draws=n_draws,
                                    rng=seed + zlib.crc32(f"{t.a}|{t.b}|{t.m}".encode()))
            row["proto_error"] = ea
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def spearman(x, y) -> float:
    """Spearman rho; NaN when either input is constant or has fewer than 3 values."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else float("nan")


def spearman_within(df: pd.DataFrame, x: str, y: str, by: str = "m") -> float:
    """Spearman rho within each stratum of `by`, averaged with weights = stratum size. Strata
    where rho is undefined are skipped. This is the primary Exp 1 statistic (D-016)."""
    rs, ws = [], []
    for _, g in df.groupby(by):
        r = spearman(g[x], g[y])
        if np.isfinite(r):
            rs.append(r)
            ws.append(len(g))
    return float(np.average(rs, weights=ws)) if rs else float("nan")


def spearman_by(df: pd.DataFrame, x: str, y: str, by: str = "m") -> dict:
    return {int(k): spearman(g[x], g[y]) for k, g in df.groupby(by)}


def category_resamples(tasks: pd.DataFrame, n_boot: int = 1000,
                       seed: int = 0) -> Iterator[np.ndarray]:
    """Row indices of bootstrap resamples over categories: categories are drawn with
    replacement and task (a, b) appears count(a) * count(b) times. Draws that keep fewer than
    two tasks are redrawn."""
    if len(tasks) < 2:
        return
    rng = np.random.default_rng(seed)
    cats = np.array(sorted(set(tasks.a) | set(tasks.b)))
    a, b = tasks.a.to_numpy(), tasks.b.to_numpy()
    rows = np.arange(len(tasks))
    done = 0
    while done < n_boot:
        counts = pd.Series(rng.choice(cats, len(cats))).value_counts()
        w = pd.Series(a).map(counts).fillna(0).to_numpy() * \
            pd.Series(b).map(counts).fillna(0).to_numpy()
        if w.sum() < 2:
            continue
        done += 1
        yield np.repeat(rows, w.astype(int))


def category_bootstrap(columns: dict[str, np.ndarray], a, b, stat, n_boot: int = 2000,
                       seed: int = 0) -> np.ndarray:
    """Bootstrap draws of `stat(means)` resampling categories (the project's category bootstrap,
    `exp1.category_resamples`): categories are drawn with replacement and each prompt of task
    (a, b) is weighted count(a) * count(b). `means` maps each column to its weighted mean, so
    ratios of means are resampled together. Prompts share categories, so this is wider than a
    bootstrap over category pairs (2026-12-02 review)."""
    a, b = np.asarray(a), np.asarray(b)
    task = pd.Series([f"{x}\x00{y}" for x, y in zip(a, b, strict=True)]).astype("category")
    codes = task.cat.codes.to_numpy()
    n_task = len(task.cat.categories)
    first = pd.Series(codes).drop_duplicates().index.to_numpy()
    ta, tb = np.empty(n_task, object), np.empty(n_task, object)
    ta[codes[first]], tb[codes[first]] = a[first], b[first]
    cats = np.array(sorted(set(a) | set(b)))
    ia = np.searchsorted(cats, ta.astype(str))
    ib = np.searchsorted(cats, tb.astype(str))
    counts = np.bincount(codes, minlength=n_task).astype(float)
    sums = {k: np.bincount(codes, np.asarray(v, float), n_task) for k, v in columns.items()}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        c = np.bincount(rng.integers(0, len(cats), len(cats)), minlength=len(cats))
        w = c[ia] * c[ib]
        tot = (w * counts).sum()
        out[i] = stat({k: (w * s).sum() / tot for k, s in sums.items()}) if tot else np.nan
    return out


def bootstrap_ci(tasks: pd.DataFrame, stat: Callable[[pd.DataFrame], float],
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of `stat` under the category bootstrap."""
    vals = [stat(tasks.iloc[i]) for i in category_resamples(tasks, n_boot, seed)]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def permutation_null(tasks: pd.DataFrame, x: str, y: str, by: str = "m", n_perm: int = 1000,
                     seed: int = 0) -> np.ndarray:
    """Null distribution of spearman_within(x, y): y permuted across tasks within each stratum,
    so the m structure is kept."""
    rng = np.random.default_rng(seed)
    df = tasks[[x, y, by]].reset_index(drop=True)
    yv = df[y].to_numpy()
    groups = [np.flatnonzero(df[by].to_numpy() == v) for v in df[by].unique()]
    out = []
    for _ in range(n_perm):
        yp = yv.copy()
        for idx in groups:
            yp[idx] = yv[rng.permutation(idx)]
        out.append(spearman_within(df.assign(_perm=yp), x, "_perm", by))
    return np.array(out)


def category_permutation_null(tasks: pd.DataFrame, x: str, y: str, by: str = "m",
                              n_perm: int = 1000, seed: int = 0) -> np.ndarray:
    """Null distribution of spearman_within(x, y) that keeps the category structure of both
    variables (Mantel-style; review B2, D-016 update 2026-11-29): the categories on the x side
    are relabelled by a random permutation pi, so task (a, b, m) gets x(pi(a), pi(b), m). Tasks
    share categories, and category main effects explain much of both variables, so shuffling
    tasks (`permutation_null`) gives a null that is too narrow. Tasks whose relabelled
    counterpart does not exist are dropped from that draw."""
    rng = np.random.default_rng(seed)
    df = tasks[["a", "b", by, x, y]].reset_index(drop=True)
    cats = np.array(sorted(set(df.a) | set(df.b)))
    lookup = dict(zip(zip(df.a, df.b, df[by], strict=True), df[x], strict=True))
    out = []
    for _ in range(n_perm):
        pi = dict(zip(cats, rng.permutation(cats), strict=True))
        xp = np.array([lookup.get((pi[a], pi[b], v), np.nan)
                       for a, b, v in zip(df.a, df.b, df[by], strict=True)], dtype=float)
        d = df.assign(_x=xp)
        out.append(spearman_within(d[np.isfinite(xp)], "_x", y, by))
    return np.array(out)


def fit_snr_gain(snr, err) -> float:
    """Least-squares alpha in err ~ H(alpha * snr). alpha = 1: the LLM errs like the prototype
    learner on its neutral representations; alpha > 1: it does better (as if SNR were higher);
    alpha < 1: worse."""
    snr, err = np.asarray(snr, dtype=float), np.asarray(err, dtype=float)
    ok = np.isfinite(snr) & np.isfinite(err)
    snr, err = snr[ok], err[ok]

    def loss(log_alpha):
        return float(np.mean((norm.sf(np.exp(log_alpha) * snr) - err) ** 2))

    res = minimize_scalar(loss, bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
    return float(np.exp(res.x))


def add_m_dummies(df: pd.DataFrame, ms: list[int]) -> list[str]:
    """One-hot columns for m (first level dropped), added in place; returns their names."""
    cols = []
    for v in sorted(ms)[1:]:
        df[f"m_{v}"] = (df.m == v).astype(float)
        cols.append(f"m_{v}")
    return cols


def incremental_r2(fit: pd.DataFrame, ev: pd.DataFrame, base: list[str], added: list[str],
                   y: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Held-out R^2 of OLS y ~ base vs y ~ base + added (fit on `fit`, scored on `ev`), and the
    gain with a category-bootstrap CI and the bootstrap fraction of gains <= 0."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    cols = base + added
    f = fit.dropna(subset=cols + [y])
    e = ev.dropna(subset=cols + [y]).reset_index(drop=True)
    p0 = LinearRegression().fit(f[base].astype(float), f[y]).predict(e[base].astype(float))
    p1 = LinearRegression().fit(f[cols].astype(float), f[y]).predict(e[cols].astype(float))
    yy = e[y].to_numpy()
    gains = np.array([r2_score(yy[i], p1[i]) - r2_score(yy[i], p0[i])
                      for i in category_resamples(e, n_boot, seed)])
    r2_base, r2_full = float(r2_score(yy, p0)), float(r2_score(yy, p1))
    return {"base": base, "added": added, "r2_base": r2_base, "r2_full": r2_full,
            "gain": r2_full - r2_base,
            "ci95": [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))],
            "p_le_0": float((1 + np.sum(gains <= 0)) / (1 + len(gains))), "n_fit": len(f),
            "n_eval": len(e)}


def learning_slopes(tasks: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per direction (a, b) with at least two values of m: OLS slope of each column on log2(m).
    Compares how fast theory and LLM error fall with m, pair by pair."""
    rows = []
    for (a, b), g in tasks.groupby(["a", "b"]):
        if g.m.nunique() < 2:
            continue
        x = np.log2(g.m.to_numpy(dtype=float))
        row = {"a": a, "b": b, "n_m": g.m.nunique()}
        for c in cols:
            v = g[c].to_numpy(dtype=float)
            row[c] = float(np.polyfit(x, v, 1)[0]) if np.isfinite(v).all() else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=["a", "b", "n_m", *cols])  # columns even when empty


def learning_curve_table(tasks: pd.DataFrame, cols: list[str], n_boot: int = 1000,
                         seed: int = 0) -> pd.DataFrame:
    """Mean of each column per m, with a category-bootstrap 95% CI."""
    rows = []
    for m, g in tasks.groupby("m"):
        g = g.reset_index(drop=True)
        for c in cols:
            lo, hi = bootstrap_ci(g, lambda d, c=c: float(d[c].mean()), n_boot, seed)
            rows.append({"m": int(m), "measure": c, "mean": float(g[c].mean()),
                         "ci_low": lo, "ci_high": hi, "n_tasks": len(g)})
    return pd.DataFrame(rows)
