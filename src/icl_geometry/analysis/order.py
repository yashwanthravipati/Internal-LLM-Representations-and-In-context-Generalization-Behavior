"""Demo-order effects in Exp 1, and what they do to the theory comparison (T-026; exploratory).

At small m the model often continues the pattern of the demo labels instead of using the
categories: with alternating labels ("bar foo bar foo") it answers the label that continues the
alternation. The prototype learner of Sorscher's theory ignores order, so these prompts add
error, and noise, that no geometry can predict. Prompt orders are drawn at random, so the mix of
patterns differs between tasks and shifts task-level error too.

Terms:

* `seq`: the demo labels in prompt order, 1 = the query's correct label, 0 = the other label
  ("0101": the correct label is shown second and fourth).
* `pattern`: alternating (the label switches at every demo), blocked (one switch) or other.
* `pattern_answer`: whether continuing the pattern gives the correct label: an alternating
  sequence continues with the opposite of the last label, a blocked one with the last label.
  "continues" = the correct answer continues the pattern, "breaks" = it breaks it, "none" for
  other sequences.
* Order-adjusted measure: the prompt's value minus the mean over prompts with the same m and
  `seq` in *other* category pairs, plus the mean at that m. Task means of it estimate task
  difficulty as if every task had the same mix of orders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

PATTERNS = ("alternating", "blocked", "other")
PATTERN_ANSWERS = ("continues", "breaks", "none")
ANIMATE = frozenset({"animal", "person"})


def label_sequence(demos: list[dict], correct_label: str) -> str:
    return "".join("1" if d["label"] == correct_label else "0" for d in demos)


def pattern(seq: str) -> str:
    switches = sum(x != y for x, y in zip(seq, seq[1:], strict=False))
    if switches == len(seq) - 1:
        return "alternating"
    return "blocked" if switches == 1 else "other"


def pattern_answer(seq: str) -> str:
    p = pattern(seq)
    if p == "other":
        return "none"
    last_is_correct = seq[-1] == "1"
    continues = last_is_correct if p == "blocked" else not last_is_correct
    return "continues" if continues else "breaks"


def pair_type(superordinates: list[str], related: bool) -> str:
    """'animate vs inanimate' when exactly one category is an animal or person category."""
    if related:
        return "related"
    n_animate = sum(s in ANIMATE for s in superordinates)
    return "animate vs inanimate" if n_animate == 1 else "other unrelated"


def add_order_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Adds seq, pattern, pattern_answer, last_correct (the last demo shows the correct label)
    and pair (unordered category pair, the unit that cross-validation keeps together)."""
    df = df.copy()
    df["seq"] = [label_sequence(ds, c) for ds, c in zip(df.demos, df.correct_label, strict=True)]
    df["pattern"] = df.seq.map(pattern)
    df["pattern_answer"] = df.seq.map(pattern_answer)
    df["last_correct"] = df.seq.str[-1].eq("1").astype(float)
    df["pair"] = ["|".join(sorted(p)) for p in df.category_pair]
    return df


def cell_means_leave_pair_out(df: pd.DataFrame, y: str, cell: list[str] | None = None,
                              group: str = "pair") -> np.ndarray:
    """For each row, the mean of `y` over rows in the same cell (default m and seq) whose
    `group` differs. Falls back to the full cell mean if the cell has no other group."""
    cell = cell or ["m", "seq"]
    key = df[cell].astype(str).agg("|".join, axis=1)
    v = df[y].to_numpy(dtype=float)
    tot = pd.Series(v).groupby(key.to_numpy()).transform("sum").to_numpy()
    cnt = key.map(key.value_counts()).to_numpy(dtype=float)
    gkey = key + "#" + df[group].astype(str)
    gtot = pd.Series(v).groupby(gkey.to_numpy()).transform("sum").to_numpy()
    gcnt = gkey.map(gkey.value_counts()).to_numpy(dtype=float)
    rest = cnt - gcnt
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(rest > 0, (tot - gtot) / rest, tot / cnt)
    return out


def order_adjusted(df: pd.DataFrame, y: str) -> np.ndarray:
    """`y` minus its leave-pair-out (m, seq) cell mean, plus the mean of `y` at the row's m."""
    by_m = df.groupby("m")[y].transform("mean").to_numpy(dtype=float)
    return df[y].to_numpy(dtype=float) - cell_means_leave_pair_out(df, y) + by_m


def pattern_effect(df: pd.DataFrame, m: int, y: str = "correct", n_perm: int = 10000,
                   seed: int = 0, n_boot: int = 2000) -> dict:
    """Mean y when the correct answer continues an alternating or blocked label sequence minus
    when it breaks one, among prompts with m demos per class (the T-026 order effect; D-023 P2).
    One-sided p from a within-task permutation: the continues/breaks labels are shuffled among
    each task's patterned prompts, so task difficulty is held fixed. 95% CI from the category
    bootstrap (prompts share categories; `exp1.category_resamples`)."""
    from icl_geometry.analysis.exp1 import category_resamples

    g = df[(df.m == m) & df.pattern_answer.isin(["continues", "breaks"])].reset_index(drop=True)
    v = g[y].to_numpy(dtype=float)
    lab = (g.pattern_answer == "continues").to_numpy()
    gid = g.groupby(["a", "b", "m"]).ngroup().to_numpy()
    grouped = np.argsort(gid, kind="stable")  # positions, task by task

    def diff(labels):
        return v[labels].mean() - v[~labels].mean()

    obs = diff(lab)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    perm = np.empty_like(lab)
    for i in range(n_perm):
        shuffled = np.lexsort((rng.random(len(v)), gid))  # task by task, random within task
        perm[grouped] = lab[shuffled]
        null[i] = diff(perm)
    boots = []
    for idx in category_resamples(g, n_boot, seed):
        lb = lab[idx]
        if lb.any() and (~lb).any():
            boots.append(v[idx][lb].mean() - v[idx][~lb].mean())
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) >= 20 else (np.nan, np.nan))
    return {"m": m, "difference": float(obs), "n": len(g),
            "p_one_sided": float((1 + (null >= obs).sum()) / (n_perm + 1)),
            "null_95pct": float(np.percentile(null, 95)), "ci95": [float(lo), float(hi)],
            "n_perm": n_perm, "n_boot": len(boots)}


def accuracy_table(df: pd.DataFrame, by: list[str], y: str = "correct") -> pd.DataFrame:
    g = df.groupby(by)[y]
    return pd.DataFrame({"accuracy": g.mean(), "n": g.size()}).reset_index()


# ---------------------------------------------------------------------------
# Predicting the LLM's margin per prompt (cross-validated over category pairs)
# ---------------------------------------------------------------------------


def design(df: pd.DataFrame, geometry: list[str]) -> dict[str, list[str]]:
    """Adds one-hot and interaction columns in place; returns the nested feature sets.

    base: m and the correct label's identity (label prior). order: + one column per (m, seq).
    geometry: + the learner margins. order + geometry: both. order x geometry: + each margin
    times each pattern (does the evidence count less when the order suggests an answer?)."""
    base = []
    for v in sorted(df.m.unique())[1:]:
        df[f"m_{v}"] = (df.m == v).astype(float)
        base.append(f"m_{v}")
    for lab in sorted(df.correct_label.unique())[1:]:
        df[f"label_{lab.strip()}"] = (df.correct_label == lab).astype(float)
        base.append(f"label_{lab.strip()}")
    order = []
    for (m, s), _ in df.groupby(["m", "seq"]):
        df[f"seq_{m}_{s}"] = ((df.m == m) & (df.seq == s)).astype(float)
        order.append(f"seq_{m}_{s}")
    inter = []
    for g in geometry:
        for p in PATTERNS:
            df[f"{g}_x_{p}"] = df[g] * (df.pattern == p)
            inter.append(f"{g}_x_{p}")
    return {"base": base, "order": base + order, "geometry": base + geometry,
            "order + geometry": base + order + geometry,
            "order x geometry": base + order + inter}


def cv_predictions(df: pd.DataFrame, y: str, feature_sets: dict[str, list[str]],
                   group: str = "pair", n_folds: int = 5) -> pd.DataFrame:
    """Out-of-fold OLS predictions of `y` for each feature set; folds keep groups together."""
    out = pd.DataFrame(index=df.index)
    folds = list(GroupKFold(n_splits=n_folds).split(df, groups=df[group]))
    for name, cols in feature_sets.items():
        pred = np.full(len(df), np.nan)
        X, yy = df[cols].to_numpy(dtype=float), df[y].to_numpy(dtype=float)
        for tr, te in folds:
            pred[te] = LinearRegression().fit(X[tr], yy[tr]).predict(X[te])
        out[name] = pred
    return out


def prediction_scores(y: np.ndarray, correct: np.ndarray, pred: np.ndarray) -> dict:
    """R^2 of the margin, and how often the sign of the predicted margin matches whether the
    LLM answered correctly (predicting its answer, not the right answer)."""
    hit = (pred > 0) == correct.astype(bool)
    return {"r2": float(r2_score(y, pred)), "answer_agreement": float(hit.mean())}
