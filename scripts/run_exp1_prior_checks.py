"""Checks of the content-free prior (D-036; EXPLORATORY), following the contextual-calibration
literature (Zhao et al. 2021; Zhou et al. 2024).

    uv run python scripts/run_exp1_prior_checks.py \
        --fixedctx results/<val fixed-context Exp 1 run> \
        --fit-behavior results/<val behavior> --behavior results/<test behavior> \
        --theory results/<Exp 1 analysis run, val and test tasks> \
        --fit-prompt-level results/<val prompt-level run> \
        --prompt-level results/<test prompt-level run> \
        --incontext results/<test in-context run> --align results/<test readout-alignment run>

No model is run. The content-free prior is the model's foo-vs-bar log-odds with the query
replaced by "N/A" (Zhao et al. 2021's contextual calibration; `cf_margin`, signed toward the
correct label). D-035 found it predicts the model's answers far better than anything else. The
review asks five things before it can carry a claim:

1. **Is "N/A" a good estimate of the context's bias?** In the fixed-context run every query of
   a context shares its demos, so the context bias can also be estimated from the queries
   themselves (batch calibration, Zhou et al. 2024): the label-stratified mean of the
   first-label log-odds over the context's queries (Reif & Schwartz 2024), leave-one-out for
   the query being scored. Reported: the batch estimate against "N/A" across contexts (slope,
   R^2, mean and spread of the gap), and per context the accuracy raw, after "N/A"
   calibration, after batch calibration and at the best threshold (an upper bound for any
   shift), with the within-context AUROC (Jiang et al. 2023: error from an offset vs from
   poor discrimination); the accuracy-optimal weight on each estimate (a weight below 1 for
   "N/A" but near 1 for the batch estimate would mean "N/A" is a noisy estimate, not that the
   bias is non-additive).
2. **What generates the prior?** On the main runs: the prior by m = 2 label order, against the
   predictions of candidate rules (recency, anti-recency, bigram successor, alternation,
   period-4 cycle); a linear model of the prior from the label sequence alone (labels by
   position from the end, per m, and the label set), fitted on val and scored on test, with a
   null from sequences shuffled across prompts; and the correctness model with that
   *predicted* prior in place of the measured one: the share of the prior's gain that the
   label sequence explains from outside the model.
3. **Does the theory predict the evidence once the prior is removed?** P1's statistic (theory
   error vs the LLM's soft error, Spearman within m) with the soft error computed after
   removing the prior (w = 1, and the accuracy-optimal w from val), at the theory run's layer,
   with category-bootstrap CIs.
4. **Additivity.** In the fixed-context run (items crossed with contexts): margin = item term +
   (sign of the correct label) x context bias, fitted by alternating least squares; the
   variance it explains, how the context term tracks "N/A" and the batch estimate, and whether
   the evidence slope varies with the bias (a drift-like effect, Urai et al. 2019). On the
   main runs: a prior x evidence interaction in the correctness model.
5. **A fair internal comparator.** By m and pattern answer on test: the LLM, the theory, the
   prototype learner on the prompt's own demos in neutral representations and in the model's
   own in-context states (an m-shot learner, Sorscher's), and the linear decoder trained across
   prompts (readout alignment), which can partly learn the task itself.

Outputs: batch_prior.csv, batch_summary.csv, order_prior.csv, sequence_model.csv,
theory_calibrated.csv, additivity.csv, comparator.csv, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import prior_checks
from run_exp1_prompt_predictor import add_evidence, add_prior, loglik
from run_exp1_sequence_theory import load_prompts
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from icl_geometry import io
from icl_geometry.analysis.causal import demo_contexts
from icl_geometry.analysis.exp1 import bootstrap_ci, spearman_within
from icl_geometry.analysis.sequence_theory import design_columns, fit_probit, predict, scores
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import load_domains

W_GRID = np.round(np.arange(0, 1.51, 0.05), 2)
TASK = ["a", "b", "m"]


def first_label_coords(df: pd.DataFrame) -> pd.DataFrame:
    """correct_first and the margins in first-label-word coordinates (log-odds of the label
    set's first word over its second): margin_first, cf_first."""
    first = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    cf = (df.correct_label == df.label_set.map(first)).to_numpy()
    s = np.where(cf, 1.0, -1.0)
    return df.assign(correct_first=cf, sign=s, margin_first=s * df.margin.to_numpy(),
                     cf_first=s * df.cf_margin.to_numpy())


# ---------------------------------------------------------------------------
# 1. The batch estimate of the context bias
# ---------------------------------------------------------------------------


def loo_stratified_batch(df: pd.DataFrame, ctx: str = "ctx") -> np.ndarray:
    """Per prompt: the label-stratified mean of margin_first over the *other* queries of its
    context, 1/2 (mean over first-label queries + mean over second-label queries). NaN when a
    class has no other query."""
    out = np.full(len(df), np.nan)
    x = df.margin_first.to_numpy()
    cf = df.correct_first.to_numpy()
    for _, idx in df.groupby(ctx).indices.items():
        xs, cs = x[idx], cf[idx]
        s1, n1 = xs[cs].sum(), cs.sum()
        s0, n0 = xs[~cs].sum(), (~cs).sum()
        for j, i in enumerate(idx):
            if cs[j]:
                m1 = (s1 - xs[j]) / (n1 - 1) if n1 > 1 else np.nan
                m0 = s0 / n0 if n0 else np.nan
            else:
                m0 = (s0 - xs[j]) / (n0 - 1) if n0 > 1 else np.nan
                m1 = s1 / n1 if n1 else np.nan
            out[i] = 0.5 * (m1 + m0)
    return out


def loo_batch_unlabeled(df: pd.DataFrame, ctx: str = "ctx") -> np.ndarray:
    """Per prompt: the plain mean of margin_first over the other queries of its context, using
    no labels (batch calibration as published, Zhou et al. 2024). NaN for a lone query."""
    x = df.margin_first.to_numpy()
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby(ctx).indices.items():
        if len(idx) > 1:
            out[idx] = (x[idx].sum() - x[idx]) / (len(idx) - 1)
    return out


def oracle_accuracy(x: np.ndarray, y: np.ndarray) -> float:
    """Best accuracy of `x > t` for y over all thresholds t (an upper bound for any shift)."""
    order = np.argsort(x)
    ys = np.asarray(y, bool)[order]
    # predicting True above position k: correct = (#False at or below k) + (#True above k)
    false_below = np.concatenate([[0], np.cumsum(~ys)])
    true_above = ys.sum() - np.concatenate([[0], np.cumsum(ys)])
    return float((false_below + true_above).max() / len(ys))


def batch_prior(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-context table and summary of the "N/A" vs batch estimates (check 1)."""
    df = df.assign(bc_loo=loo_stratified_batch(df), bc_unlab=loo_batch_unlabeled(df))
    rows = []
    for c, g in df.groupby("ctx"):
        y = g.correct_first.to_numpy()
        x = g.margin_first.to_numpy()
        both = y.any() and (~y).any()
        full = 0.5 * (x[y].mean() + x[~y].mean()) if both else np.nan
        ok = np.isfinite(g.bc_loo.to_numpy())
        rows.append({
            "ctx": c, "m": int(g.m.iloc[0]), "n": len(g), "n_first": int(y.sum()),
            "cf_first": float(g.cf_first.iloc[0]), "bc_first": full,
            "auroc": float(roc_auc_score(y, x)) if both else np.nan,
            "acc_raw": float(((x > 0) == y).mean()),
            "acc_cc": float(((x - g.cf_first.to_numpy() > 0) == y).mean()),
            "acc_bc_loo": float(((x[ok] - g.bc_loo.to_numpy()[ok] > 0) == y[ok]).mean())
            if ok.any() else np.nan,
            "acc_bc_unlab": float(((x - g.bc_unlab.to_numpy() > 0) == y).mean())
            if len(g) > 1 else np.nan,
            "acc_oracle": oracle_accuracy(x, y)})
    t = pd.DataFrame(rows)
    ok = t.bc_first.notna()
    slope, icpt = np.polyfit(t.cf_first[ok], t.bc_first[ok], 1)
    r = np.corrcoef(t.cf_first[ok], t.bc_first[ok])[0, 1]
    gap = (t.cf_first - t.bc_first)[ok]
    acc = {}
    y = df.correct_first.to_numpy()
    okp = np.isfinite(df.bc_loo.to_numpy())
    for name, est in (("cc", df.cf_first.to_numpy()), ("bc_loo", df.bc_loo.to_numpy()),
                      ("bc_unlab", df.bc_unlab.to_numpy())):
        curve = [float(((df.margin_first.to_numpy()[okp] - w * est[okp] > 0) == y[okp]).mean())
                 for w in W_GRID]
        acc[name] = {"w_best": float(W_GRID[int(np.argmax(curve))]), "acc_best": max(curve),
                     "acc_w1": curve[int(np.flatnonzero(W_GRID == 1.0)[0])],
                     "acc_w0": curve[0]}
    w = t.n.to_numpy(float)
    summ = {"n_contexts": len(t), "n_prompts": len(df),
            "bc_on_cf_slope": float(slope), "bc_on_cf_intercept": float(icpt),
            "bc_cf_r2": float(r**2), "gap_mean": float(gap.mean()), "gap_sd": float(gap.std()),
            "cf_sd": float(t.cf_first[ok].std()), "bc_sd": float(t.bc_first[ok].std()),
            "weights": acc,
            **{f"mean_{k}": float(np.average(t[k][t[k].notna()], weights=w[t[k].notna()]))
               for k in ("auroc", "acc_raw", "acc_cc", "acc_bc_loo", "acc_bc_unlab",
                         "acc_oracle")}}
    return t, summ


# ---------------------------------------------------------------------------
# 2. What generates the prior
# ---------------------------------------------------------------------------


def label_sequence(df: pd.DataFrame) -> pd.Series:
    """Demo labels in first-label coordinates, 'F'/'S', in prompt order."""
    first = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    return pd.Series(["".join("F" if d["label"] == first[ls] else "S" for d in demos)
                      for demos, ls in zip(df.demos, df.label_set, strict=True)],
                     index=df.index)


def rule_predictions(seq: str) -> dict[str, float]:
    """+1 (first label) / -1 (second) / NaN per candidate rule for the next label."""
    v = {"F": 1.0, "S": -1.0}
    last = v[seq[-1]]
    prev = [i for i in range(len(seq) - 1) if seq[i] == seq[-1]]
    bigram = v[seq[prev[-1] + 1]] if prev else np.nan
    alternating = all(seq[i] != seq[i + 1] for i in range(len(seq) - 1))
    return {"recency": last, "anti_recency": -last, "bigram_successor": bigram,
            "alternation": -last if alternating else np.nan,
            "period4_cycle": v[seq[-4]] if len(seq) >= 4 else np.nan}


def order_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean prior (first-label log-odds with no query) per m = 2 label order, with each rule's
    prediction."""
    d = df[df.m == 2].assign(seq=label_sequence(df[df.m == 2]))
    t = d.groupby("seq").agg(n=("cf_first", "size"), cf_first=("cf_first", "mean"),
                             cf_first_sd=("cf_first", "std"),
                             margin_first=("margin_first", "mean")).reset_index()
    # split each order's prior into the part that flips with the labels (the order effect:
    # half the difference from its mirror order) and the part that does not (a standing lean
    # toward one label word)
    by = t.set_index("seq").cf_first
    mirror = t.seq.str.translate(str.maketrans("FS", "SF"))
    t["order_part"] = 0.5 * (t.cf_first.to_numpy() - by.reindex(mirror).to_numpy())
    t["label_lean"] = 0.5 * (t.cf_first.to_numpy() + by.reindex(mirror).to_numpy())
    rules = pd.DataFrame([rule_predictions(s) for s in t.seq])
    return pd.concat([t, rules], axis=1)


def sequence_features(df: pd.DataFrame, max_len: int = 8) -> tuple[np.ndarray, list[str]]:
    """Design of the prior from the label sequence alone: the label at each position from the
    end (+1/-1, first-label coordinates), separately per m; an intercept per m; the label set."""
    seq = label_sequence(df)
    cols, names = [], []
    ms = sorted(df.m.unique())
    for m in ms:
        on = (df.m == m).to_numpy(float)
        cols.append(on)
        names.append(f"m{m}")
        for k in range(1, min(2 * m, max_len) + 1):
            cols.append(on * np.array([(1.0 if s[-k] == "F" else -1.0) if len(s) >= k else 0.0
                                       for s in seq]))
            names.append(f"m{m}_pos-{k}")
    for ls in sorted(df.label_set.unique())[1:]:
        cols.append((df.label_set == ls).to_numpy(float))
        names.append(f"set_{ls}")
    return np.column_stack(cols), names


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def sequence_model(fit_df: pd.DataFrame, df: pd.DataFrame, n_null: int, seed: int = 0) -> dict:
    """Fit the prior from the label sequence on val, score it on test, with a null from
    sequences shuffled across prompts within m."""
    Xv, names = sequence_features(fit_df)
    Xt, _ = sequence_features(df)
    beta, *_ = np.linalg.lstsq(Xv, fit_df.cf_first.to_numpy(), rcond=None)
    pred_v, pred_t = Xv @ beta, Xt @ beta
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_null):
        perm_v = np.concatenate([rng.permutation(i) for i in fit_df.groupby("m").indices.values()])
        idx_v = np.concatenate(list(fit_df.groupby("m").indices.values()))
        Xs = Xv.copy()
        Xs[idx_v] = Xv[perm_v]
        b, *_ = np.linalg.lstsq(Xs, fit_df.cf_first.to_numpy(), rcond=None)
        null.append(r2(df.cf_first.to_numpy(), Xt @ b))
    return {"coefficients": dict(zip(names, map(float, beta), strict=True)),
            "r2_val": r2(fit_df.cf_first.to_numpy(), pred_v),
            "r2_test": r2(df.cf_first.to_numpy(), pred_t),
            "r2_test_null_95": float(np.percentile(null, 95)) if null else np.nan,
            "pred_val": pred_v, "pred_test": pred_t}


def correctness_gains(fit_df: pd.DataFrame, df: pd.DataFrame, extra: dict[str, str],
                      n_folds: int = 5) -> pd.DataFrame:
    """Test log-likelihood per prompt of probit models (order + m + label intercepts, plus the
    given z-scored evidence columns), fitted on val; and val out-of-fold log-likelihood."""
    labels = sorted(set(df.correct_label) | set(fit_df.correct_label))
    ms = sorted(set(fit_df.m) | set(df.m))
    yv, yt = fit_df.correct.to_numpy(float), df.correct.to_numpy(float)
    folds = list(GroupKFold(n_splits=n_folds).split(fit_df, yv, fit_df.pair))
    rows = []
    for name, cols in extra.items():
        ev = tuple(cols)
        Xv, _ = design_columns(fit_df, labels, order=True, evidence=ev, m_levels=ms)
        Xt, _ = design_columns(df, labels, order=True, evidence=ev, m_levels=ms)
        p_oof = np.full(len(fit_df), np.nan)
        for tr, te in folds:
            p_oof[te] = predict(Xv[te], fit_probit(Xv[tr], yv[tr]), np.zeros(len(te)))
        w = fit_probit(Xv, yv)
        pt = predict(Xt, w, np.zeros(len(df)))
        rows.append({"model": name, "val_oof_loglik": float(loglik(yv, p_oof).mean()),
                     "test_loglik": float(loglik(yt, pt).mean()),
                     "test_auroc": scores(yt, pt)["auroc"],
                     **{f"coef_{n}": float(v) for n, v in zip(
                         design_columns(fit_df, labels, order=True, evidence=ev,
                                        m_levels=ms)[1], w, strict=True) if n.startswith("w_")}})
    t = pd.DataFrame(rows)
    base = t.set_index("model").loc["order"]
    t["test_gain_over_order"] = t.test_loglik - base.test_loglik
    t["val_gain_over_order"] = t.val_oof_loglik - base.val_oof_loglik
    return t


# ---------------------------------------------------------------------------
# 3. The theory against the evidence once the prior is removed
# ---------------------------------------------------------------------------


def theory_calibrated(beh: pd.DataFrame, theory: pd.DataFrame, ws: dict[str, float],
                      n_boot: int) -> pd.DataFrame:
    """P1's statistic with the LLM soft error after removing w x the prior."""
    rows = []
    for name, w in ws.items():
        soft = 1 / (1 + np.exp(beh.margin - w * beh.cf_margin))
        t = beh.assign(soft=soft).groupby(TASK).soft.mean().reset_index().merge(
            theory[[*TASK, "theory_error"]], on=TASK)
        rho = spearman_within(t, "theory_error", "soft")
        lo, hi = bootstrap_ci(t, lambda d: spearman_within(d, "theory_error", "soft"), n_boot)
        by_m = {int(m): spearman_within(g, "theory_error", "soft") for m, g in t.groupby("m")}
        rows.append({"llm_error": name, "w": w, "rho_within_m": rho, "ci_low": lo,
                     "ci_high": hi, "n_tasks": len(t),
                     **{f"rho_m{m}": v for m, v in by_m.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Additivity
# ---------------------------------------------------------------------------


def fit_additive(df: pd.DataFrame, n_iter: int = 200, tol: float = 1e-10) -> dict:
    """margin(c, q) = beta_q + sign(c, q) * gamma_c by alternating least squares, where sign is
    +1 when the query's correct label is its label set's first word (gamma_c is the context's
    bias toward the first label). Returns the item and context terms and the fit."""
    y = df.margin.to_numpy(float)
    s = df.sign.to_numpy(float)
    qi = df.query_item.astype("category").cat.codes.to_numpy()
    ci = df.ctx.astype("category").cat.codes.to_numpy()
    nq, nc = qi.max() + 1, ci.max() + 1
    beta, gamma = np.zeros(nq), np.zeros(nc)
    cq, cc = np.bincount(qi, minlength=nq), np.bincount(ci, minlength=nc)
    prev = np.inf
    for _ in range(n_iter):
        beta = np.bincount(qi, y - s * gamma[ci], nq) / cq
        gamma = np.bincount(ci, s * (y - beta[qi]), nc) / cc
        sse = float(np.sum((y - beta[qi] - s * gamma[ci]) ** 2))
        if prev - sse < tol:
            break
        prev = sse
    fitted = beta[qi] + s * gamma[ci]
    return {"r2_additive": r2(y, fitted),
            "r2_items_only": r2(y, (np.bincount(qi, y, nq) / cq)[qi]),
            "r2_context_only": r2(y, s * (np.bincount(ci, s * y, nc) / cc)[ci]),
            "beta": pd.Series(beta, index=df.query_item.astype("category").cat.categories),
            "gamma": pd.Series(gamma, index=df.ctx.astype("category").cat.categories),
            "resid": y - fitted}


def evidence_slopes(df: pd.DataFrame, beta: pd.Series) -> pd.Series:
    """Per context: slope of the margin on the item term (how strongly the item's evidence is
    read in that context)."""
    d = df.assign(b=df.query_item.map(beta))
    out = {}
    for c, g in d.groupby("ctx"):
        if len(g) >= 4 and g.b.std() > 0:
            out[c] = float(np.polyfit(g.b, g.margin, 1)[0])
    return pd.Series(out)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixedctx", required=True, help="val fixed-context Exp 1 behavior run")
    ap.add_argument("--fit-behavior", nargs="+", required=True, help="val behavior run")
    ap.add_argument("--behavior", nargs="+", required=True, help="test behavior run")
    ap.add_argument("--theory", required=True, help="Exp 1 analysis run (val and test tasks)")
    ap.add_argument("--fit-prompt-level", required=True)
    ap.add_argument("--prompt-level", required=True)
    ap.add_argument("--incontext", default=None, help="test in-context run (comparator)")
    ap.add_argument("--align", default=None, help="test readout-alignment run (comparator)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-null", type=int, default=50)
    ap.add_argument("--desc", default="prior-checks")
    args = ap.parse_args()

    # fixed-context run: contexts are identical demo blocks
    fd = io.REPO_ROOT / args.fixedctx
    fcfg = io.RunConfig.from_yaml(fd / "config.yaml")
    fprompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / fcfg.prompt_set))
    if set(fprompts.split) != {"val"}:
        raise SystemExit("--fixedctx must be a val run")
    fx = pd.read_parquet(fd / "behavior.parquet").merge(fprompts, on="prompt_id")
    fx = first_label_coords(fx.assign(ctx=fx.prompt_id.map(demo_contexts(fprompts))))
    if fx.groupby("ctx").cf_first.std().max() > 1e-6:
        raise SystemExit("the content-free margin varies within a context")

    fit_df, fit_src = load_prompts(args.fit_behavior, args.theory, None, None)
    df, src = load_prompts(args.behavior, args.theory, None, fit_src["layer"])
    if fit_src["split"] != "val" or src["split"] == "val":
        raise SystemExit("fit on val, evaluate on another split")
    fit_df = first_label_coords(add_prior(add_evidence(fit_df, None, args.fit_prompt_level,
                                                       args.fit_behavior), args.fit_behavior))
    df = first_label_coords(add_prior(add_evidence(df, None, args.prompt_level, args.behavior),
                                      args.behavior))
    theory = pd.read_parquet(io.REPO_ROOT / args.theory / "tasks.parquet")
    tlayer = int(fit_src["layer"])

    cfg = io.RunConfig(exp="exp1priorchecks", model=df.model.iloc[0],
                       prompt_set=",".join(args.behavior), desc=args.desc,
                       extra=vars(args) | {"theory_layer": tlayer, "fit_split": fit_src["split"],
                                           "split": src["split"]})
    with io.Run(cfg) as run:
        # 1. batch vs "N/A"
        bt, bsum = batch_prior(fx)
        bt.to_csv(run.path("batch_prior.csv"), index=False)
        bsum_m = {int(m): batch_prior(g)[1] for m, g in fx.groupby("m")}
        pd.DataFrame([{"m": "all", **{k: v for k, v in bsum.items() if k != "weights"}}]
                     + [{"m": m, **{k: v for k, v in s.items() if k != "weights"}}
                        for m, s in bsum_m.items()]).to_csv(run.path("batch_summary.csv"),
                                                            index=False)

        # 2. what generates the prior
        ot = order_table(df)
        ot.to_csv(run.path("order_prior.csv"), index=False)
        rules = [c for c in ("recency", "anti_recency", "bigram_successor", "alternation",
                             "period4_cycle")]
        agree = {r: float((np.sign(ot.order_part) == ot[r])[ot[r].notna()].mean())
                 for r in rules}
        sm = sequence_model(fit_df, df, args.n_null)
        for d, p in ((fit_df, sm["pred_val"]), (df, sm["pred_test"])):
            d["prior_seq"] = d.sign * p  # signed toward the correct label, like `prior`
        for c in ("prior", "prior_seq", "neutral_prototype"):
            mu, sd = fit_df[c].mean(), fit_df[c].std()
            fit_df[f"z_{c}"], df[f"z_{c}"] = (fit_df[c] - mu) / sd, (df[c] - mu) / sd
        for d in (fit_df, df):
            d["z_px"] = d.z_prior * d.z_neutral_prototype
        gains = correctness_gains(fit_df, df, {
            "order": [], "measured prior + order": ["z_prior"],
            "sequence-predicted prior + order": ["z_prior_seq"],
            "measured prior + prototype + order": ["z_prior", "z_neutral_prototype"],
            "measured prior x prototype + order": ["z_prior", "z_neutral_prototype", "z_px"]})
        gains.to_csv(run.path("sequence_model.csv"), index=False)
        g = gains.set_index("model").test_gain_over_order
        share = float(g["sequence-predicted prior + order"] / g["measured prior + order"])

        # 3. the theory against the evidence
        acc = [float(((fit_df.margin - w * fit_df.cf_margin) > 0).mean()) for w in W_GRID]
        w_val = float(W_GRID[int(np.argmax(acc))])
        th = theory[(theory.layer == tlayer) & (theory.split == src["split"])]
        tc = theory_calibrated(df, th, {"raw": 0.0, f"prior removed (w = {w_val}, val)": w_val,
                                        "prior removed (w = 1)": 1.0}, args.n_boot)
        tc.to_csv(run.path("theory_calibrated.csv"), index=False)

        # 4. additivity (fixed context)
        ad = fit_additive(fx)
        gam = ad["gamma"]
        ctx_cf = fx.groupby("ctx").cf_first.first()
        ctx_bc = bt.set_index("ctx").bc_first
        slopes = evidence_slopes(fx, ad["beta"])
        add = {"r2_additive": ad["r2_additive"], "r2_items_only": ad["r2_items_only"],
               "r2_context_only": ad["r2_context_only"],
               "corr_gamma_cf": float(np.corrcoef(gam[ctx_cf.index], ctx_cf)[0, 1]),
               "corr_gamma_bc": float(pd.concat([gam, ctx_bc], axis=1).dropna().corr()
                                      .iloc[0, 1]),
               "evidence_slope_mean": float(slopes.mean()),
               "evidence_slope_sd": float(slopes.std()),
               "corr_slope_abs_gamma": float(np.corrcoef(slopes, gam[slopes.index].abs())[0, 1]),
               "interaction_test_gain": float(
                   g["measured prior x prototype + order"]
                   - g["measured prior + prototype + order"])}
        pd.DataFrame([add]).to_csv(run.path("additivity.csv"), index=False)

        # 5. comparator by stratum (test)
        comp = df[["prompt_id", *TASK, "pattern_answer", "correct", "neutral_prototype"]].merge(
            th[[*TASK, "theory_error"]], on=TASK, how="left")
        if args.incontext:
            inc = pd.read_parquet(io.REPO_ROOT / args.incontext / "prompts.parquet",
                                  columns=["prompt_id", "prototype"])
            comp = comp.merge(inc, on="prompt_id", how="left", validate="one_to_one")
        crow = []
        for (m, pa), gg in comp.groupby(["m", "pattern_answer"]):
            r = {"m": int(m), "pattern_answer": pa, "n": len(gg),
                 "llm": float(gg.correct.mean()),
                 "theory": float(1 - gg.theory_error.mean()),
                 "prototype_neutral": float((gg.neutral_prototype > 0).mean())}
            if "prototype" in gg:
                r["prototype_incontext"] = float((gg.prototype > 0).mean())
            crow.append(r)
        comp_t = pd.DataFrame(crow)
        if args.align:
            prof = pd.read_csv(io.REPO_ROOT / args.align / "profile.csv")
            for pos in ("query_item", "decision"):
                p = prof[prof.position == pos].set_index("stratum").decoder_accuracy
                comp_t[f"decoder_{pos}"] = [p.get(f"m={m} {pa}", np.nan)
                                            for m, pa in zip(comp_t.m, comp_t.pattern_answer,
                                                             strict=True)]
        comp_t.to_csv(run.path("comparator.csv"), index=False)

        summary = {"exploratory": True, "split": src["split"], "fit_split": fit_src["split"],
                   "theory_layer": tlayer, "batch": bsum, "batch_by_m": bsum_m,
                   "rule_agreement_m2": agree,
                   "sequence_model": {k: v for k, v in sm.items() if not k.startswith("pred")},
                   "sequence_share_of_prior_gain": share, "w_val": w_val,
                   "correctness_models": gains.to_dict("records"),
                   "theory_calibrated": tc.to_dict("records"), "additivity": add,
                   "comparator": comp_t.to_dict("records")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(prior_checks({"priorchecks": run.dir}), run.path("prior_checks.png"))

        def md(x, nd=3):
            return x.round(nd).to_markdown(index=False)

        wb = bsum["weights"]
        lines = [
            f"# Checks of the content-free prior ({cfg.model})", "",
            "**EXPLORATORY (D-036).** Choices on val; test is "
            f"`{', '.join(args.behavior)}`; theory `{args.theory}` (layer {tlayer}). The prior "
            "is the model's log-odds with the query replaced by \"N/A\" (`cf_margin`).", "",
            f"## 1. \"N/A\" vs the batch estimate (val fixed context, {bsum['n_contexts']} "
            f"contexts, {bsum['n_prompts']} prompts)", "",
            f"Batch estimate on \"N/A\": slope {bsum['bc_on_cf_slope']:.3f}, intercept "
            f"{bsum['bc_on_cf_intercept']:+.3f}, R^2 {bsum['bc_cf_r2']:.3f}; gap (N/A - batch) "
            f"mean {bsum['gap_mean']:+.3f}, SD {bsum['gap_sd']:.3f} (SD of N/A "
            f"{bsum['cf_sd']:.3f}, of batch {bsum['bc_sd']:.3f}).", "",
            "Accuracy (prompt-weighted over contexts): raw "
            f"{bsum['mean_acc_raw']:.3f}, after N/A calibration {bsum['mean_acc_cc']:.3f}, after "
            f"leave-one-out batch calibration {bsum['mean_acc_bc_loo']:.3f} (label-stratified: "
            "uses the categories of the *other* queries, never the scored one's) or "
            f"{bsum['mean_acc_bc_unlab']:.3f} (plain mean, no labels, as published), best "
            "threshold per "
            f"context {bsum['mean_acc_oracle']:.3f}; within-context AUROC "
            f"{bsum['mean_auroc']:.3f}. Accuracy-optimal weight: N/A w = {wb['cc']['w_best']} "
            f"({wb['cc']['acc_best']:.3f}), batch w = {wb['bc_loo']['w_best']} "
            f"({wb['bc_loo']['acc_best']:.3f}).", "",
            md(pd.read_csv(run.path("batch_summary.csv"))), "",
            "## 2. What generates the prior (test)", "",
            "Mean prior (first-label log-odds, no query) by m = 2 label order (F = the label "
            "set's first word), with each rule's prediction (+1 first, -1 second):", "",
            md(ot), "", "`order_part` = half the difference from the mirror order (flips with "
            "the labels); `label_lean` = half the sum (a standing lean toward one label word). "
            f"Share of orders where a rule matches the sign of `order_part`: {agree}.", "",
            "Prior from the label sequence alone (positions from the end per m, label set; "
            f"fitted on val): R^2 val {sm['r2_val']:.3f}, test {sm['r2_test']:.3f} (shuffled "
            f"sequences, 95th percentile: {sm['r2_test_null_95']:.3f}).", "",
            "Correctness models (probit with order, m and label intercepts; fitted on val):", "",
            md(gains, 4), "",
            f"The sequence-predicted prior keeps **{share:.0%}** of the measured prior's test "
            "gain over order.", "",
            "## 3. The theory against the LLM with the prior removed (test)", "",
            md(tc), "",
            "## 4. Additivity (val fixed context)", "",
            md(pd.DataFrame([add])), "",
            "`r2_additive`: margin = item term + sign x context bias; `corr_gamma_cf` / "
            "`corr_gamma_bc`: the fitted context bias against N/A and the batch estimate; "
            "`corr_slope_abs_gamma`: whether the item evidence is read more weakly in strongly "
            "biased contexts (drift-like); `interaction_test_gain`: test log-likelihood gain of "
            "a prior x prototype term.", "",
            "## 5. Comparator by stratum (test)", "", md(comp_t), "",
            "`prototype_incontext`: the prototype learner on the prompt's own demos in the "
            "model's own in-context states (an m-shot learner); `decoder_*`: the linear decoder "
            "trained across prompts (readout alignment), which can partly learn the task.", "",
            "![checks](prior_checks.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:30]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
