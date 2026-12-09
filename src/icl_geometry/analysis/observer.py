"""Observer models of the Exp 1 behavior (D-037, T-102; exploratory).

The LLM is treated as a subject in a two-alternative task and described by an observer that uses
only quantities from outside the model: the geometry of the items' neutral representations and
the sequence of demo labels. Pieces:

* **Signal detection per task** (`pair_sdt`): for each unordered category pair and m, the
  model's log-odds toward the pair's first category (alphabetical) over its queries give a
  sensitivity (d' and the bias-free AUROC) and a criterion. Sorscher's theory describes an
  unbiased ideal prototype reader, so it should predict sensitivity better than raw error.
* **The sequence prior** (`dbm_predictive`, `sequence_prior_features`, `fit_sequence_prior`):
  Yu & Cohen's (2008) Dynamic Belief Model. A hidden rate gamma persists from one observation
  to the next with probability alpha and is otherwise redrawn from a uniform prior; the
  predictive P(next = 1) is the posterior mean. It is run on the demo labels twice: on
  transitions (repeat vs alternate, the model of Yu & Cohen's sequential effects) and on label
  identity (a leaky base rate). Both give log-odds toward the label set's first word; their
  weights and a standing lean per label set are fitted, by least squares on val, to the model's
  content-free margin.
* **Bayesian evidence** (`pair_out_geometry`, `pair_out_llr`, `calibrate_llr`): an observer
  that sees the m demos of each class and the query in the neutral representation, assumes
  Gaussian categories sharing a within-category covariance Sigma (pooled over the items of the
  *other* categories, so the prompt's own items never inform it, and shrunk toward isotropy by
  lambda), and does not know the class means: the posterior
  predictive of class k is N(xbar_k, Sigma (1 + 1/m)), so the log-likelihood ratio toward the
  query's category is (xbar_a - xbar_b)' [Sigma (1 + 1/m)]^-1 (x - (xbar_a + xbar_b) / 2).
  lambda = 1 is the Euclidean prototype learner of Sorscher's theory. A Gaussian model of a
  2048-dimensional representation is not exactly right, so the LLR is calibrated by one factor
  k (`calibrate_llr`: the k that maximises the likelihood of the true categories under
  sigmoid(k * LLR)); k * LLR is then the ideal observer's posterior log-odds, and the ideal
  observer's accuracy is the share of prompts with LLR > 0.
* **Observers** fitted to whether the LLM answers correctly (`fit_logistic`, `fit_switching`):
  - Bayesian: logit P(correct) = w_p * prior + w_e * evidence + b * s, with prior and evidence
    signed toward the correct label and s = +1 when the correct label is the label set's first
    word (b absorbs any lean toward a label word not in the prior). w_e = 1 uses the evidence
    as strongly as the calibrated ideal observer; w_p / w_e measures how much more the model
    relies on its sequence prior than on the evidence (the ideal observer's prior is flat:
    labels are counterbalanced).
  - Simple biased prototype observer: the prototype margin with a free gain per m in place of
    the evidence.
  - Strategy switching: on each prompt the model follows the sequence prior with probability
    pi = sigmoid(c0 + c1 |prior|), answering sigmoid(kappa * prior), and otherwise the evidence
    (with the same per-m terms as the Bayesian observer). Adding (Bayesian) against switching
    is a model comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Signal detection per task
# ---------------------------------------------------------------------------


def pair_sdt(df: pd.DataFrame) -> pd.DataFrame:
    """Per unordered category pair and m: d', AUROC and criterion of the model's log-odds toward
    the pair's first category (c1, alphabetical), with the mean soft and hard error. `df` needs
    a, b, m, margin (signed toward the correct label) and correct; with demo_set, d' is also
    computed on even and odd demo sets (split-half reliability)."""
    c1 = np.where(df.a < df.b, df.a, df.b)
    c2 = np.where(df.a < df.b, df.b, df.a)
    is1 = (df.a.to_numpy() == c1)
    z = np.where(is1, df.margin.to_numpy(), -df.margin.to_numpy())  # toward c1's label
    d = pd.DataFrame({"c1": c1, "c2": c2, "m": df.m.to_numpy(), "is1": is1, "z": z,
                      "soft": expit(-df.margin.to_numpy()),
                      "err": 1 - df.correct.to_numpy(float),
                      "half": (df.demo_set.to_numpy() % 2) if "demo_set" in df else 0})

    def dprime(g):
        a, b = g.z[g.is1], g.z[~g.is1]
        if len(a) < 2 or len(b) < 2:
            return np.nan
        sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        return float((a.mean() - b.mean()) / sd) if sd > 0 else np.nan

    rows = []
    for (x, y, m), g in d.groupby(["c1", "c2", "m"]):
        both = g.is1.any() and (~g.is1).any()
        rows.append({"a": x, "b": y, "m": int(m), "n": len(g), "dprime": dprime(g),
                     "auroc": float(roc_auc_score(g.is1, g.z)) if both else np.nan,
                     "criterion": float(0.5 * (g.z[g.is1].mean() + g.z[~g.is1].mean()))
                     if both else np.nan,
                     "soft_error": float(g.soft.mean()), "error": float(g.err.mean()),
                     "dprime_even": dprime(g[g.half == 0]),
                     "dprime_odd": dprime(g[g.half == 1])})
    return pd.DataFrame(rows)


def theory_pairs(tasks: pd.DataFrame) -> pd.DataFrame:
    """Per unordered pair and m from directed theory tasks (a, b, m, snr, theory_error): the
    theory's sensitivity (SNR_c1 + SNR_c2), criterion toward c1 ((SNR_c1 - SNR_c2) / 2) and
    mean error, with c1 the alphabetically first category."""
    t = tasks.set_index(["a", "b", "m"])
    rows = []
    for (a, b, m) in t.index:
        if a < b and (b, a, m) in t.index:
            s1, s2 = t.loc[(a, b, m), "snr"], t.loc[(b, a, m), "snr"]
            rows.append({"a": a, "b": b, "m": int(m), "theory_sensitivity": float(s1 + s2),
                         "theory_criterion": float(0.5 * (s1 - s2)),
                         "theory_error": float(0.5 * (t.loc[(a, b, m), "theory_error"]
                                                      + t.loc[(b, a, m), "theory_error"]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# The sequence prior: Yu & Cohen's Dynamic Belief Model
# ---------------------------------------------------------------------------

_GRID = (np.arange(201) + 0.5) / 201


def dbm_predictive(obs, alpha: float, grid: np.ndarray = _GRID) -> float:
    """P(next observation = 1) under the Dynamic Belief Model with a uniform prior on the rate:
    the belief persists with probability alpha and is otherwise redrawn from the prior."""
    p0 = np.full(len(grid), 1.0 / len(grid))
    post = p0.copy()
    for x in obs:
        prior = alpha * post + (1 - alpha) * p0
        post = prior * (grid if x else 1 - grid)
        post /= post.sum()
    return float(((alpha * post + (1 - alpha) * p0) * grid).sum())


def _logit(p: float) -> float:
    return float(np.log(p) - np.log1p(-p))


def sequence_prior_features(seqs, alpha_trans: float, alpha_label: float) -> np.ndarray:
    """[n, 2]: log-odds toward the first label word (F) from the Dynamic Belief Model on
    transitions (repeat vs alternate, signed by the last label) and on label identity. `seqs`
    are strings over {F, S} in prompt order."""
    cache: dict[str, tuple[float, float]] = {}
    out = np.empty((len(seqs), 2))
    for i, s in enumerate(seqs):
        if s not in cache:
            trans = [int(s[k] == s[k - 1]) for k in range(1, len(s))]
            q = dbm_predictive(trans, alpha_trans)  # P(next repeats the last label)
            p = dbm_predictive([int(c == "F") for c in s], alpha_label)  # P(next is F)
            cache[s] = (_logit(q) * (1 if s[-1] == "F" else -1), _logit(p))
        out[i] = cache[s]
    return out


def _design(feats: np.ndarray, label_sets, sets: list[str], use: tuple[int, ...]) -> np.ndarray:
    cols = [feats[:, j] for j in use] + [(np.asarray(label_sets) == ls).astype(float)
                                         for ls in sets]
    return np.column_stack(cols)


def fit_sequence_prior(seqs, label_sets, target, alphas=None,
                       use: tuple[int, ...] = (0, 1)) -> dict:
    """Least-squares fit of the content-free margin (first-label log-odds) on the DBM features
    `use` (0 = transitions, 1 = label identity) and one intercept per label set, with each
    alpha chosen on a grid by R^2. Returns the alphas, coefficients, label sets and R^2."""
    alphas = np.round(np.arange(0.05, 1.0001, 0.05), 2) if alphas is None else alphas
    target = np.asarray(target, float)
    sets = sorted(set(label_sets))
    best = None
    grid_t = alphas if 0 in use else [1.0]
    grid_l = alphas if 1 in use else [1.0]
    for at in grid_t:
        for al in grid_l:
            X = _design(sequence_prior_features(seqs, at, al), label_sets, sets, use)
            beta, *_ = np.linalg.lstsq(X, target, rcond=None)
            r2 = 1 - np.mean((target - X @ beta) ** 2) / np.var(target)
            if best is None or r2 > best["r2"]:
                best = {"alpha_trans": float(at), "alpha_label": float(al),
                        "coef": [float(v) for v in beta], "sets": sets, "use": list(use),
                        "r2": float(r2)}
    return best


def predict_sequence_prior(model: dict, seqs, label_sets) -> np.ndarray:
    """First-label log-odds predicted by a `fit_sequence_prior` model (label sets not seen in
    the fit get no intercept)."""
    feats = sequence_prior_features(seqs, model["alpha_trans"], model["alpha_label"])
    X = _design(feats, label_sets, model["sets"], tuple(model["use"]))
    return X @ np.asarray(model["coef"])


# ---------------------------------------------------------------------------
# Bayesian evidence
# ---------------------------------------------------------------------------


def pair_out_geometry(R: np.ndarray, pool_rows: np.ndarray, pool_cats) -> dict:
    """What `pair_out_llr` needs for one representation R ([items, d]): the pooled within-
    category scatter S of the pool items (rows `pool_rows` of R, categories `pool_cats`), its
    eigenvalues and eigenvectors V, R and the category-centred pool items in V's coordinates,
    and each category's rows among the latter."""
    cats = np.asarray(pool_cats)
    X = np.empty((len(pool_rows), R.shape[1]))
    rows_of = {}
    for c in np.unique(cats):
        k = np.flatnonzero(cats == c)
        X[k] = R[pool_rows[k]] - R[pool_rows[k]].mean(0)
        rows_of[str(c)] = k
    sig, V = np.linalg.eigh(X.T @ X)
    XV = X @ V
    return {"RV": R @ V, "XV": XV, "sig": np.clip(sig, 0, None), "rows_of": rows_of,
            "trS": float(np.einsum("ij,ij->", X, X)), "N": len(X), "C": len(rows_of)}


def demo_index(df: pd.DataFrame, pos: dict[str, int]) -> dict[int, tuple]:
    """Per m: (row indices, query rows, [n, m] demo rows of the query's class, of the other)."""
    out = {}
    for m, idx in df.groupby("m").indices.items():
        g = df.iloc[idx]
        q = np.array([pos[i] for i in g.query_item])
        A = np.array([[pos[d["item"]] for d in ds if d["category"] == a]
                      for ds, a in zip(g.demos, g.a, strict=True)])
        B = np.array([[pos[d["item"]] for d in ds if d["category"] == b]
                      for ds, b in zip(g.demos, g.b, strict=True)])
        if A.shape != (len(g), m) or B.shape != (len(g), m):
            raise ValueError("demos must hold m items of each class")
        out[int(m)] = (idx, q, A, B)
    return out


def pair_out_llr(df: pd.DataFrame, geom: dict, pos: dict[str, int], lam: float,
                 index: dict | None = None) -> np.ndarray:
    """Per prompt (columns demos, query_item, a, b, m): the log-likelihood ratio toward the
    query's category for Gaussian categories with a shared covariance and unknown means
    estimated from the prompt's m demos per class,

        LLR = (xbar_a - xbar_b)' [Sigma (1 + 1/m)]^-1 (x - (xbar_a + xbar_b) / 2),

    with Sigma = (1 - lam) S_-ab / n' + lam * mu I: the pooled within-category covariance of
    the *other* categories (the prompt's two categories left out, so neither its demos nor its
    query inform Sigma), shrunk toward its mean variance mu. Leaving them out matters: with
    fewer items than dimensions, a covariance that contains the query has directions in which
    every item sits exactly on its category mean, and an observer that whitens with it is
    near-perfect for no real reason. Computed with one eigendecomposition of the full scatter
    (`pair_out_geometry`) and a Woodbury downdate per pair. lam = 1: the Euclidean prototype
    learner (scaled by 1 / mu)."""
    RV, XV, sig, rows_of = geom["RV"], geom["XV"], geom["sig"], geom["rows_of"]
    d = RV.shape[1]
    pair = np.array(["|".join(sorted(t)) for t in zip(df.a, df.b, strict=True)])
    out = np.empty(len(df))
    for m, (idx, q, A, B) in (index or demo_index(df, pos)).items():
        pm = pair[idx]
        for key in np.unique(pm):
            k = np.flatnonzero(pm == key)
            ca, cb = key.split("|")
            U = XV[np.r_[rows_of[ca], rows_of[cb]]]
            n_out = geom["N"] - len(U) - (geom["C"] - 2)
            mu = (geom["trS"] - np.einsum("ij,ij->", U, U)) / (n_out * d)
            ma, mb, x = RV[A[k]].mean(1), RV[B[k]].mean(1), RV[q[k]]
            D, Q = ma - mb, x - 0.5 * (ma + mb)
            if lam >= 1:
                val = np.einsum("nd,nd->n", D, Q) / mu
            else:
                c = (1 - lam) / n_out
                a = c * sig + lam * mu
                Da, Qa = D / a, Q / a
                K = np.eye(len(U)) / c - (U / a) @ U.T
                Z = np.linalg.solve(K, U @ Qa.T)
                val = np.einsum("nd,nd->n", Da, Q) + np.einsum("nr,rn->n", Da @ U.T, Z)
            out[idx[k]] = val / (1 + 1 / m)
    return out


def calibrate_llr(llr: np.ndarray) -> float:
    """The factor k maximising sum log sigmoid(k * llr) over prompts (llr signed toward the true
    category): k * llr is then the ideal observer's calibrated posterior log-odds."""
    llr = np.asarray(llr, float)
    scale = np.std(llr) or 1.0
    res = minimize(lambda v: -log_expit(v[0] / scale * llr).sum(), x0=[1.0], method="L-BFGS-B",
                   bounds=[(1e-6, None)])
    return float(res.x[0] / scale)


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------


def nll_logistic(w: np.ndarray, X: np.ndarray, y: np.ndarray,
                 offset: np.ndarray | float = 0.0) -> tuple[float, np.ndarray]:
    z = X @ w + offset
    nll = -np.sum(y * log_expit(z) + (1 - y) * log_expit(-z))
    grad = X.T @ (expit(z) - y)
    return float(nll), grad


def fit_logistic(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    """Maximum-likelihood weights of logit P(y = 1) = X w (+ a fixed `offset` per row; no
    intercept unless X has one)."""
    off = 0.0 if offset is None else np.asarray(offset, float)
    res = minimize(nll_logistic, np.zeros(X.shape[1]), args=(X, np.asarray(y, float), off),
                   jac=True, method="L-BFGS-B")
    return res.x


def switching_prob(theta: np.ndarray, prior: np.ndarray, Xev: np.ndarray) -> np.ndarray:
    """P(correct) of the strategy-switching observer. theta = (c0, c1, kappa, *beta): with
    probability pi = sigmoid(c0 + c1 |prior|) the answer follows the sequence prior,
    sigmoid(kappa * prior); otherwise it follows the evidence, sigmoid(Xev @ beta)."""
    c0, c1, kappa = theta[:3]
    pi = expit(c0 + c1 * np.abs(prior))
    return pi * expit(kappa * prior) + (1 - pi) * expit(Xev @ np.asarray(theta[3:]))


def fit_switching(prior: np.ndarray, Xev: np.ndarray, y: np.ndarray, starts: int = 4,
                  seed: int = 0) -> np.ndarray:
    """Maximum-likelihood theta of `switching_prob`, best of several starts."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    k = 3 + Xev.shape[1]

    def nll(th):
        p = np.clip(switching_prob(th, prior, Xev), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(p) + (1 - y) * np.log1p(-p))

    best = None
    for i in range(starts):
        x0 = np.r_[0.0, 0.0, 1.0, np.zeros(k - 3)] if i == 0 else rng.normal(0, 1, k)
        res = minimize(nll, x0, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def loglik(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log1p(-p)


def sensitivity_from_auroc(auc: float) -> float:
    """Equal-variance d' implied by an AUROC: sqrt(2) * Phi^-1(AUROC)."""
    from scipy.stats import norm

    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))
