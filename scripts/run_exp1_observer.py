"""Observer models of the Exp 1 behavior (D-037, T-102; EXPLORATORY). No model is run.

    # 1. fit on val (choose the layer and shrinkage, fit every observer), per model
    uv run python scripts/run_exp1_observer.py --mode fit --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<val behavior> --theory results/<Exp 1 analysis run> \
        --knowledge qwen3.5-2b-base [--fixedctx results/<val fixed-context run>] \
        [--align results/<val readout-alignment run>]
    # 2. freeze: the fit runs' specifications -> configs/observer_frozen.yaml, and the frozen
    #    predictions for a new prompt set; commit both before step 3 or 4
    uv run python scripts/run_exp1_observer.py --mode freeze --fit-runs results/<2B fit> \
        results/<9B fit> [--new-prompts data/prompts/exp1_orders70_test.jsonl]
    # 3. evaluate once on test (refuses unless the frozen file is committed and the tree clean)
    uv run python scripts/run_exp1_observer.py --mode test --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<test behavior> --theory results/<Exp 1 analysis run> \
        [--fixedctx results/<test fixed-context run>] [--align results/<test readout run>]
    # 4. the new prompt set, once its behavior run exists
    uv run python scripts/run_exp1_observer.py --mode test-new --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<behavior run on the new prompt set>

See analysis/observer.py for the models. All observers use quantities from outside the model:
the label sequence (the Dynamic Belief Model's two parts, transitions and label identity, with
alphas fitted on val to the content-free margin) and geometry (the Bayesian log-likelihood
ratio of the prompt's own demos, calibrated to the ideal observer, or the prototype margin).
Every observer has a baseline per m, as the references do.

* bayesian: logit P(correct) = sum_m [w_t,m T + w_l,m L + w_e,m E] 1{m} + b s + b_z s 1{zip_zap}
  + a_m (T, L: the DBM parts signed toward the correct label; E: calibrated evidence). w_e,m = 1
  uses the evidence as strongly as the calibrated ideal observer. The prior-to-evidence ratio
  per m is SD(prior part of the logit) / SD(evidence part): 0 for the ideal observer, whose
  prior is flat (labels are counterbalanced).
* simple: the same with the prototype margin in place of E.
* switching: with probability sigmoid(c0 + c1 |P|) the answer follows the combined DBM prior P
  (sigmoid(kappa P)), else the evidence branch (the per-m E, label and baseline terms).
* ideal: sigmoid(E). References (probit, order categories, m and label intercepts): order;
  theory + order; prototype + order; measured content-free prior + order.

Reported (fit: val; test: test): signal detection per pair (does Eq. 1 predict sensitivity
better than raw error?), and per directed task the theory against the model's soft error with
the *predicted* sequence prior removed; the sequence prior's R^2 against the flexible linear
model and the pattern categories; calibration with no extra model runs (the margin minus the
bias predicted from the label sequence by a DBM fitted to the batch estimate of the
fixed-context run, cross-validated over category pairs in fit mode); observers (val out of
fold / test, with category-bootstrap gains); the Bayesian weights and ratios with CIs; label
orders (frozen prior vs measured); readout efficiency per m (the model's sensitivity over that
of the linear decoder of its own states).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from run_exp1_analysis import load_behavior, neutral_reps
from run_exp1_prior_checks import (
    batch_prior,
    first_label_coords,
    label_sequence,
    sequence_features,
)
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from icl_geometry import io
from icl_geometry.analysis import observer as ob
from icl_geometry.analysis.causal import demo_contexts
from icl_geometry.analysis.exp1 import _merged, bootstrap_ci, category_resamples, spearman_within
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.analysis.prompt_level import layer_reps, prompt_margins
from icl_geometry.analysis.sequence_theory import design_columns, fit_probit, predict
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

FROZEN = "configs/observer_frozen.yaml"
W_GRID = np.round(np.arange(0, 1.51, 0.05), 2)
MS = (2, 4)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def load_runs(behavior: list[str], theory: str | None) -> tuple[pd.DataFrame, int | None]:
    """Prompts + behavior with order columns, first-label coordinates, label sequences and (with
    a theory run) the task SNR at the theory run's selected layer."""
    prompts, beh = load_behavior(behavior)
    df = add_order_columns(_merged(prompts[prompts.experiment == "exp1"], beh)
                           .reset_index(drop=True))
    df = first_label_coords(df)
    df["seq"] = label_sequence(df)
    layer = None
    if theory:
        layer = int(json.loads((io.REPO_ROOT / theory / "summary.json").read_text())
                    ["selected_layer"])
        th = pd.read_parquet(io.REPO_ROOT / theory / "tasks.parquet")
        th = th[(th.layer == layer) & (th.split == df.split.iloc[0])]
        df = df.merge(th[["a", "b", "m", "snr", "theory_error"]], on=["a", "b", "m"],
                      how="left", validate="many_to_one")
    return df, layer


def prompts_frame(path: str) -> pd.DataFrame:
    """A prompt set with no behavior yet (for frozen predictions), in the same columns."""
    p = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / path))
    p = p[p.experiment == "exp1"].reset_index(drop=True)
    p["a"] = p.query_attrs.map(lambda q: q["category"])
    p["b"] = [c[1] if c[0] == a else c[0] for c, a in zip(p.category_pair, p.a, strict=True)]
    p = add_order_columns(p)
    first = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    cf = (p.correct_label == p.label_set.map(first)).to_numpy()
    p = p.assign(correct_first=cf, sign=np.where(cf, 1.0, -1.0))
    p["seq"] = label_sequence(p)
    return p


def load_fixedctx(path: str) -> pd.DataFrame:
    d = io.REPO_ROOT / path
    p = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / io.RunConfig.from_yaml(d / "config.yaml")
                                   .prompt_set))
    fx = pd.read_parquet(d / "behavior.parquet").merge(p, on="prompt_id")
    fx = first_label_coords(fx.assign(ctx=fx.prompt_id.map(demo_contexts(p))))
    fx["pair"] = ["|".join(sorted(c)) for c in fx.category_pair]
    return fx.assign(seq=label_sequence(fx))


class Evidence:
    """Neutral representations of every item the prompts use (one layer held at a time) and the
    pooled within-category scatter of the item pool; Bayesian LLRs and prototype margins for
    any prompt frame."""

    def __init__(self, model: str, knowledge: str | None, frames: list[pd.DataFrame]):
        self.states, self.row_of, _ = neutral_reps(model)
        pool = exp1_items(PromptConfig(name="x", experiment="exp1", split="val",
                                       knowledge=knowledge), load_domains())
        pool = pool[pool.item.isin(self.row_of)]
        self.category_items = {c: list(g.item) for c, g in pool.groupby("category")}
        used = set(pool.item)
        for f in frames:
            used |= set(f.query_item) | {d["item"] for ds in f.demos for d in ds}
        missing = sorted(i for i in used if i not in self.row_of)
        if missing:
            raise SystemExit(f"{len(missing)} items lack neutral states (e.g. {missing[:3]})")
        self.items = sorted(used)
        self.pos = {it: i for i, it in enumerate(self.items)}
        self.pool_rows = np.array([self.pos[i] for i in pool.item])
        self.pool_cats = pool.category.to_numpy()
        self._R, self._geom = {}, {}

    def R(self, layer: int) -> np.ndarray:
        if layer not in self._R:
            self._R = {layer: layer_reps(self.states, self.row_of, self.items, layer)}
            self._geom = {}
        return self._R[layer]

    def llr(self, df: pd.DataFrame, layer: int, lam: float, index=None) -> np.ndarray:
        """Bayesian LLR with the covariance of the categories outside each prompt's pair."""
        R = self.R(layer)
        if layer not in self._geom:
            self._geom = {layer: ob.pair_out_geometry(R, self.pool_rows, self.pool_cats)}
        return ob.pair_out_llr(df, self._geom[layer], self.pos, lam, index=index)

    def proto(self, df: pd.DataFrame, layer: int) -> np.ndarray:
        return prompt_margins(df, self.R(layer), self.pos,
                              self.category_items).proto_margin.to_numpy()


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def features(df: pd.DataFrame, spec: dict) -> dict[str, np.ndarray]:
    """Signed features of every observer for the rows of df (needs df.llr, df.proto)."""
    sp = spec["sequence_prior"]
    F = ob.sequence_prior_features(df.seq, sp["alpha_trans"], sp["alpha_label"])
    s = df.sign.to_numpy()
    prior_first = ob.predict_sequence_prior(sp, df.seq, df.label_set)
    f = {"T": s * F[:, 0], "L": s * F[:, 1], "P": s * prior_first, "prior_first": prior_first,
         "E": spec["k"] * df.llr.to_numpy(), "proto": df.proto.to_numpy(), "s": s,
         "sz": s * (df.label_set == "zip_zap").to_numpy(float)}
    for m in MS:
        f[f"m{m}"] = (df.m == m).to_numpy(float)
    return f


def sequence_signal(f: dict, spec: dict) -> np.ndarray:
    """The frozen sequence prior's sequence part signed toward the correct label: the DBM
    transition and label-identity log-odds weighted as in the content-free fit, without its
    per-label-set intercepts (D-038)."""
    sp = spec["sequence_prior"]
    parts = {0: f["T"], 1: f["L"]}
    return sum(c * parts[j] for c, j in zip(sp["coef"][: len(sp["use"])], sp["use"],
                                            strict=True))


def _per_m(f, key):
    return [f[key] * f[f"m{m}"] for m in MS]


def design(name: str, f: dict) -> np.ndarray:
    tail = [f["s"], f["sz"], *[f[f"m{m}"] for m in MS]]
    if name == "bayesian":
        return np.column_stack([*_per_m(f, "T"), *_per_m(f, "L"), *_per_m(f, "E"), *tail])
    if name == "simple":
        return np.column_stack([*_per_m(f, "T"), *_per_m(f, "L"), *_per_m(f, "proto"), *tail])
    if name == "evidence branch":
        return np.column_stack([*_per_m(f, "E"), *tail])
    raise ValueError(name)


BAYES_NAMES = ([f"w_trans_m{m}" for m in MS] + [f"w_label_m{m}" for m in MS]
               + [f"w_evidence_m{m}" for m in MS] + ["b_label", "b_label_zip_zap"]
               + [f"a_m{m}" for m in MS])

REFS = {"order": {"order": True},
        "theory + order": {"snr": True, "order": True},
        "prototype + order": {"order": True, "evidence": ("proto",)},
        "measured prior + order": {"order": True, "evidence": ("cf_margin",)}}


def fit_all(df: pd.DataFrame, spec: dict) -> dict:
    """Parameters of every observer and reference, fitted on df."""
    f = features(df, spec)
    y = df.correct.to_numpy(float)
    params = {n: ob.fit_logistic(design(n, f), y).tolist() for n in ("bayesian", "simple")}
    params["switching"] = ob.fit_switching(f["P"], design("evidence branch", f), y).tolist()
    for name, kw in REFS.items():
        X, _ = design_columns(df, spec["labels"], m_levels=spec["m_levels"], **kw)
        params[name] = fit_probit(X, y).tolist()
    return params


def predict_all(df: pd.DataFrame, spec: dict, params: dict) -> dict[str, np.ndarray]:
    f = features(df, spec)
    out = {n: expit(design(n, f) @ np.asarray(params[n])) for n in ("bayesian", "simple")}
    out["switching"] = ob.switching_prob(np.asarray(params["switching"]), f["P"],
                                         design("evidence branch", f))
    out["ideal"] = expit(f["E"])
    for name, kw in REFS.items():
        X, _ = design_columns(df, spec["labels"], m_levels=spec["m_levels"], **kw)
        out[name] = predict(X, np.asarray(params[name]), np.zeros(len(df)))
    return out


def oof_logliks(df: pd.DataFrame, spec: dict, n_folds: int = 5) -> dict[str, float]:
    """Mean val out-of-fold log-likelihood per model (folds = category pairs)."""
    y = df.correct.to_numpy(float)
    p = {}
    for tr, te in GroupKFold(n_splits=n_folds).split(df, y, df.pair):
        prm = fit_all(df.iloc[tr], spec)
        for k, v in predict_all(df.iloc[te], spec, prm).items():
            p.setdefault(k, np.full(len(df), np.nan))[te] = v
    return {k: float(ob.loglik(y, v).mean()) for k, v in p.items()}


def derived(w: np.ndarray, f: dict) -> dict[str, float]:
    """Per m: SD(prior part of the logit) / SD(evidence part), and the evidence weight."""
    out = {}
    for j, m in enumerate(MS):
        k = f[f"m{m}"] > 0
        prior_part = w[j] * f["T"][k] + w[2 + j] * f["L"][k]
        ev_part = w[4 + j] * f["E"][k]
        out[f"prior_to_evidence_sd_m{m}"] = float(np.std(prior_part) / (np.std(ev_part)
                                                                        + 1e-12))
        out[f"evidence_weight_m{m}"] = float(w[4 + j])
    return out


def bayes_weight_cis(df: pd.DataFrame, spec: dict, n_boot: int) -> pd.DataFrame:
    f = features(df, spec)
    X, y = design("bayesian", f), df.correct.to_numpy(float)
    w = ob.fit_logistic(X, y)
    est = dict(zip(BAYES_NAMES, w, strict=True)) | derived(w, f)
    draws = []
    for i in category_resamples(df, n_boot):
        wi = ob.fit_logistic(X[i], y[i])
        fi = {k: v[i] for k, v in f.items()}
        draws.append(dict(zip(BAYES_NAMES, wi, strict=True)) | derived(wi, fi))
    d = pd.DataFrame(draws)
    return pd.DataFrame([{"parameter": k, "estimate": float(v),
                          "ci_low": float(np.percentile(d[k], 2.5)),
                          "ci_high": float(np.percentile(d[k], 97.5))} for k, v in est.items()])


# ---------------------------------------------------------------------------
# analyses
# ---------------------------------------------------------------------------


def sdt_tables(df: pd.DataFrame, theory: str, layer: int, prior_first: np.ndarray, w: float,
               n_boot: int):
    """Per pair: theory vs model sensitivity, error and criterion. Per directed task: theory
    error vs the model's soft error raw and with the predicted sequence prior removed."""
    th = pd.read_parquet(io.REPO_ROOT / theory / "tasks.parquet")
    th = th[(th.layer == layer) & (th.split == df.split.iloc[0])]
    t = ob.pair_sdt(df).merge(ob.theory_pairs(th), on=["a", "b", "m"])
    t["neg_theory_error"] = -t.theory_error
    t["neg_soft_error"] = -t.soft_error
    rows = []
    for name, x, y, tab in (
            ("pair: theory error vs model soft error", "neg_theory_error", "neg_soft_error", t),
            ("pair: theory sensitivity vs model d'", "theory_sensitivity", "dprime", t),
            ("pair: theory sensitivity vs model AUROC", "theory_sensitivity", "auroc", t),
            ("pair: theory criterion vs model criterion", "theory_criterion", "criterion", t)):
        lo, hi = bootstrap_ci(tab, lambda d, x=x, y=y: spearman_within(d, x, y), n_boot)
        rows.append({"comparison": name, "rho_within_m": spearman_within(tab, x, y),
                     "ci_low": lo, "ci_high": hi,
                     **{f"rho_m{m}": spearman_within(g, x, y) for m, g in tab.groupby("m")}})
    s = df.sign.to_numpy()
    task = df.assign(raw=expit(-df.margin.to_numpy()),
                     seq_removed=expit(-(df.margin.to_numpy() - w * s * prior_first)))
    task = task.groupby(["a", "b", "m"]).agg(raw=("raw", "mean"),
                                             seq_removed=("seq_removed", "mean")).reset_index()
    task = task.merge(th[["a", "b", "m", "theory_error"]], on=["a", "b", "m"])
    for name, col in (("task: theory error vs model soft error (raw)", "raw"),
                      ("task: theory error vs soft error, predicted sequence prior removed",
                       "seq_removed")):
        lo, hi = bootstrap_ci(task, lambda d, c=col: spearman_within(d, "theory_error", c),
                              n_boot)
        rows.append({"comparison": name,
                     "rho_within_m": spearman_within(task, "theory_error", col),
                     "ci_low": lo, "ci_high": hi,
                     **{f"rho_m{m}": spearman_within(g, "theory_error", col)
                        for m, g in task.groupby("m")}})
    rel = {}
    for m, g in t.groupby("m"):
        r = g[["dprime_even", "dprime_odd"]].corr(method="spearman").iloc[0, 1]
        rel[int(m)] = float(2 * r / (1 + r)) if np.isfinite(r) else np.nan
    return t, pd.DataFrame(rows), rel


def sequence_prior_table(fit_df: pd.DataFrame, eval_df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """R^2 of the content-free margin: the DBM, its parts, the flexible linear model and the
    pattern categories (all fitted on fit_df, scored on eval_df), overall and by m."""
    y_fit, y_ev = fit_df.cf_first.to_numpy(), eval_df.cf_first.to_numpy()
    preds = {"DBM (transitions + labels)": ob.predict_sequence_prior(model, eval_df.seq,
                                                                     eval_df.label_set)}
    for use, name in (((0,), "DBM transitions only"), ((1,), "DBM labels only")):
        part = ob.fit_sequence_prior(fit_df.seq, fit_df.label_set, y_fit, use=use)
        preds[name] = ob.predict_sequence_prior(part, eval_df.seq, eval_df.label_set)
    Xf, _ = sequence_features(fit_df)
    Xe, _ = sequence_features(eval_df)
    beta, *_ = np.linalg.lstsq(Xf, y_fit, rcond=None)
    preds["linear model of positions (flexible)"] = Xe @ beta

    def key(d):
        return d.pattern + "|" + d.seq.str[-1] + "|" + d.label_set + "|" + d.m.astype(str)

    cat = fit_df.assign(k=key(fit_df)).groupby("k").cf_first.mean()
    preds["pattern categories x last label"] = key(eval_df).map(cat).fillna(cat.mean()).to_numpy()
    rows = []
    for name, p in preds.items():
        row = {"model": name, "r2": float(1 - np.mean((y_ev - p) ** 2) / np.var(y_ev))}
        for m in sorted(eval_df.m.unique()):
            k = (eval_df.m == m).to_numpy()
            row[f"r2_m{m}"] = float(1 - np.mean((y_ev[k] - p[k]) ** 2) / np.var(y_ev[k]))
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy_after(df: pd.DataFrame, bias_first: np.ndarray) -> float:
    return float(((df.margin_first.to_numpy() - bias_first > 0) == df.correct_first.to_numpy())
                 .mean())


def context_table(fx: pd.DataFrame) -> pd.DataFrame:
    """One row per fixed context: its label sequence, label set, pair and batch bias."""
    bt, _ = batch_prior(fx)
    meta = fx.groupby("ctx").agg(seq=("seq", "first"), label_set=("label_set", "first"),
                                 pair=("pair", "first")).reset_index()
    return bt.merge(meta, on="ctx")


def fit_batch_sequence_model(ct: pd.DataFrame) -> dict:
    ok = ct.bc_first.notna()
    return ob.fit_sequence_prior(ct.seq[ok], ct.label_set[ok], ct.bc_first[ok].to_numpy())


def fixedctx_calibration(fx: pd.DataFrame, spec: dict, oof: bool) -> dict:
    """Accuracy in a fixed-context run: raw, after content-free and batch calibration, at the
    best threshold, and after removing the bias predicted from the label sequence alone (a DBM
    fitted to the batch estimates: cross-validated over category pairs when `oof`, else the
    frozen val fit)."""
    ct = context_table(fx)
    _, b = batch_prior(fx)
    if oof:
        pred = pd.Series(np.nan, index=ct.ctx)
        for tr, te in GroupKFold(n_splits=5).split(ct, groups=ct.pair):
            mdl = fit_batch_sequence_model(ct.iloc[tr])
            pred.iloc[te] = ob.predict_sequence_prior(mdl, ct.seq.iloc[te],
                                                      ct.label_set.iloc[te])
        bias = fx.ctx.map(pred).to_numpy()
    else:
        mdl = spec["sequence_bias_batch"]
        bias = ob.predict_sequence_prior(mdl, fx.seq, fx.label_set)
    return {"data": "fixed context" + (" (val, out of fold over pairs)" if oof else ""),
            "n": len(fx), "raw": b["mean_acc_raw"], "content_free": b["mean_acc_cc"],
            "sequence_predicted_bias": accuracy_after(fx, bias),
            "batch_plain": b.get("mean_acc_bc_unlab"), "batch_by_label": b["mean_acc_bc_loo"],
            "best_threshold": b["mean_acc_oracle"]}


def main_calibration(df: pd.DataFrame, spec: dict, label: str) -> dict:
    """On main-run prompts of the label sets the batch model knows: accuracy raw and after
    removing the label-sequence-predicted bias."""
    mdl = spec.get("sequence_bias_batch")
    row = {"data": label, "n": len(df), "raw": accuracy_after(df, np.zeros(len(df))),
           "content_free": accuracy_after(df, df.cf_first.to_numpy())}
    if mdl:
        k = df.label_set.isin(mdl["sets"]).to_numpy()
        d = df[k]
        row |= {"n_known_label_set": int(k.sum()),
                "raw_known_label_set": accuracy_after(d, np.zeros(len(d))),
                "sequence_predicted_bias": accuracy_after(
                    d, ob.predict_sequence_prior(mdl, d.seq, d.label_set))}
    return row


def readout_efficiency(df: pd.DataFrame, align: str) -> pd.DataFrame:
    """Per m (all prompts) and on m = 2 prompts with no simple pattern: the model's sensitivity
    (AUROC of its first-label log-odds for the correct label word) over that of the linear
    decoder of its own states. Within continues/breaks strata the pattern sets the label, so
    their AUROCs mix bias with sensitivity and are left out."""
    d = io.REPO_ROOT / align
    summ = json.loads((d / "summary.json").read_text())
    sc = pd.read_parquet(d / "scores.parquet")
    rows = []
    for pos, b in summ["best_state_by_position"].items():
        s = sc[(sc.position == pos) & (sc.state == b["state"])][["prompt_id", "score"]]
        g = df.merge(s, on="prompt_id")
        for label, h in [(f"m = {m}, all", g[g.m == m]) for m in MS] + [
                ("m = 2, no simple pattern", g[(g.m == 2) & (g.pattern_answer == "none")])]:
            if len(h) < 10 or h.correct_first.nunique() < 2:
                continue
            am = roc_auc_score(h.correct_first, h.margin_first)
            ad = roc_auc_score(h.correct_first, h.score)
            dm, dd = ob.sensitivity_from_auroc(am), ob.sensitivity_from_auroc(ad)
            rows.append({"position": pos, "state": int(b["state"]), "prompts": label,
                         "n": len(h), "auroc_model": am, "auroc_decoder": ad,
                         "dprime_model": dm, "dprime_decoder": dd,
                         "readout_efficiency": dm / dd if dd > 0 else np.nan})
    return pd.DataFrame(rows)


def order_predictions(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Per m and label order: the frozen prior (first-label log-odds) against the measured
    content-free prior and the model's mean first-label log-odds."""
    d = df.assign(pred=ob.predict_sequence_prior(model, df.seq, df.label_set))
    return (d.groupby(["m", "seq"]).agg(n=("pred", "size"), predicted_prior=("pred", "mean"),
                                        measured_prior=("cf_first", "mean"),
                                        model_logodds=("margin_first", "mean"),
                                        accuracy=("correct", "mean")).reset_index())


def order_fit_stats(t: pd.DataFrame, pred: str = "predicted_prior",
                    targets=("measured_prior", "model_logodds")) -> list[dict]:
    rows = []
    for m, g in t.groupby("m"):
        for target in targets:
            if len(g) >= 3:
                rho, p_rho = spearmanr(g[pred], g[target])
                rows.append({"m": int(m), "n_orders": len(g), "prediction": pred,
                             "observed": target, "spearman": float(rho),
                             "spearman_p": float(p_rho),
                             "pearson": float(pearsonr(g[pred], g[target])[0])})
    return rows


# ---------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------


def mode_fit(args) -> None:
    df, tlayer = load_runs(args.behavior, args.theory)
    if set(df.split) != {"val"}:
        raise SystemExit("fit runs on val")
    seq_model = ob.fit_sequence_prior(df.seq, df.label_set, df.cf_first.to_numpy())
    ev = Evidence(args.model, args.knowledge, [df])
    index = ob.demo_index(df, ev.pos)
    layers = [int(x) for x in args.layers.split(",")]
    lams = [float(x) for x in args.lams.split(",")]
    base = {"sequence_prior": seq_model, "labels": sorted(set(df.correct_label)),
            "m_levels": sorted(int(m) for m in df.m.unique())}
    y = df.correct.to_numpy(float)
    sel, best = [], None
    for layer in layers:
        df["proto"] = ev.proto(df, layer)
        for lam in lams:
            df["llr"] = ev.llr(df, layer, lam, index)
            k = ob.calibrate_llr(df.llr.to_numpy())
            X = design("bayesian", features(df, base | {"k": k}))
            p = np.full(len(df), np.nan)
            for tr, te in GroupKFold(n_splits=5).split(df, y, df.pair):
                p[te] = expit(X[te] @ ob.fit_logistic(X[tr], y[tr]))
            row = {"layer": layer, "lam": lam, "k": k,
                   "ideal_accuracy": float((df.llr > 0).mean()),
                   "bayesian_oof_loglik": float(ob.loglik(y, p).mean())}
            sel.append(row)
            print(row, flush=True)
            if best is None or row["bayesian_oof_loglik"] > best["bayesian_oof_loglik"]:
                best = row
    spec = base | {"layer": best["layer"], "lam": best["lam"], "k": best["k"]}
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"], index)
    llr_proto = ev.llr(df, spec["layer"], 1.0, index)  # Sorscher's Euclidean learner
    spec["params"] = fit_all(df, spec)
    oof = oof_logliks(df, spec)
    weights = bayes_weight_cis(df, spec, args.n_boot)
    seq_table = sequence_prior_table(df, df, seq_model)
    prior_first = ob.predict_sequence_prior(seq_model, df.seq, df.label_set)
    acc = [accuracy_after(df, w * prior_first) for w in W_GRID]
    spec["w_prior_removal"] = float(W_GRID[int(np.argmax(acc))])
    cal = []
    if args.fixedctx:
        fx = load_fixedctx(args.fixedctx)
        spec["sequence_bias_batch"] = fit_batch_sequence_model(context_table(fx))
        cal.append(fixedctx_calibration(fx, spec, oof=True))
    cal.append(main_calibration(df, spec, "main (val)"))
    sdt = (sdt_tables(df, args.theory, tlayer, prior_first, spec["w_prior_removal"],
                      args.n_boot) if args.theory else None)
    ro = readout_efficiency(df, args.align) if args.align else None
    spec |= {"model": args.model, "knowledge": args.knowledge, "fit_behavior": args.behavior,
             "theory": args.theory, "theory_layer": tlayer}
    ideal = {"selected": best["ideal_accuracy"],
             "euclidean_prototype": float((llr_proto > 0).mean())}

    cfg = io.RunConfig(exp="exp1observer", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc or "observer-fit", extra=vars(args))
    with io.Run(cfg) as run:
        pd.DataFrame(sel).to_csv(run.path("selection.csv"), index=False)
        oof_t = pd.DataFrame([{"model": k, "val_oof_loglik": v} for k, v in oof.items()])
        oof_t["gain_over_order"] = oof_t.val_oof_loglik - oof["order"]
        oof_t.to_csv(run.path("observers_val.csv"), index=False)
        weights.to_csv(run.path("weights.csv"), index=False)
        seq_table.to_csv(run.path("sequence_prior.csv"), index=False)
        pd.DataFrame(cal).to_csv(run.path("calibration.csv"), index=False)
        if sdt is not None:
            sdt[0].to_csv(run.path("sdt_pairs.csv"), index=False)
            sdt[1].to_csv(run.path("sdt_summary.csv"), index=False)
        if ro is not None:
            ro.to_csv(run.path("readout_efficiency.csv"), index=False)
        run.path("spec.json").write_text(json.dumps(spec, indent=2, default=float))
        summary = {"exploratory": True, "split": "val", "mode": "fit", "spec": spec,
                   "val_oof": oof, "weights": weights.to_dict("records"),
                   "ideal_accuracy": ideal, "calibration": cal,
                   "sdt": None if sdt is None else sdt[1].to_dict("records"),
                   "dprime_reliability": None if sdt is None else sdt[2]}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        _report(run, summary, oof_t, weights, seq_table, pd.DataFrame(cal), sdt, ro,
                f"Observer fit on val ({args.model})")
        print("run dir:", run.dir)


def frozen_spec_or_exit(dry_run: bool) -> tuple[dict, list[str]]:
    p = io.REPO_ROOT / FROZEN
    if not p.exists():
        raise SystemExit(f"{FROZEN} does not exist: run --mode freeze and commit it first")
    spec = yaml.safe_load(p.read_text())
    problems = []
    if not spec.get("frozen"):
        problems.append(f"{FROZEN} is not frozen")
    head = subprocess.run(["git", "show", f"HEAD:{FROZEN}"], cwd=io.REPO_ROOT,
                          capture_output=True, text=True)
    if head.returncode or head.stdout != p.read_text():
        problems.append(f"{FROZEN} is not committed as it stands")
    if io.git_state()["dirty"] is not False:
        problems.append("the tree is not clean")
    if problems and not dry_run:
        raise SystemExit("refusing a frozen evaluation: " + "; ".join(problems)
                         + " (--dry-run reports anyway, labelled NOT FROZEN)")
    return spec, problems


def mode_freeze(args) -> None:
    models = {}
    for r in args.fit_runs:
        spec = json.loads((io.REPO_ROOT / r / "spec.json").read_text())
        spec["fit_run"] = r
        models[spec["model"]] = spec
    out = {"frozen": True, "decision": "D-037", "models": models}
    note = ""
    if args.new_prompts:
        spec = models[args.model]
        p = prompts_frame(args.new_prompts)
        ev = Evidence(spec["model"], spec["knowledge"], [p])
        p["proto"] = ev.proto(p, spec["layer"])
        p["llr"] = ev.llr(p, spec["layer"], spec["lam"])
        f = features(p, spec)
        prob = expit(design("bayesian", f) @ np.asarray(spec["params"]["bayesian"]))
        pred = (p.assign(predicted_prior_first=f["prior_first"], predicted_p_correct=prob)
                .groupby(["m", "seq"]).agg(n=("prompt_id", "size"),
                                           predicted_prior_first=("predicted_prior_first",
                                                                  "mean"),
                                           predicted_accuracy=("predicted_p_correct", "mean"))
                .reset_index())
        dest = (io.REPO_ROOT / "docs" / "predictions"
                / f"observer_{Path(args.new_prompts).stem}.csv")
        dest.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(dest, index=False)
        note = f" and {io.rel_path(dest)}"
        out["new_prompt_predictions"] = {
            "prompt_set": args.new_prompts,
            "prompt_set_hash": io.prompt_set_hash(io.read_jsonl(io.REPO_ROOT
                                                                / args.new_prompts)),
            "file": io.rel_path(dest), "model": args.model}
    (io.REPO_ROOT / FROZEN).write_text(
        "# D-037: the frozen observer specifications (written by run_exp1_observer.py --mode "
        "freeze).\n# Commit this file before --mode test / test-new; they refuse otherwise.\n"
        + yaml.safe_dump(json.loads(json.dumps(out, default=float)), sort_keys=False))
    print(f"wrote {FROZEN}{note}; commit before evaluating")


def mode_test(args) -> None:
    frozen, problems = frozen_spec_or_exit(args.dry_run)
    if args.model not in frozen["models"]:
        raise SystemExit(f"no frozen spec for {args.model}")
    spec = frozen["models"][args.model]
    fit_df, _ = load_runs(spec["fit_behavior"], spec["theory"])
    df, tlayer = load_runs(args.behavior, args.theory)
    if set(df.split) == {"val"}:
        raise SystemExit("test mode does not evaluate on val")
    ev = Evidence(args.model, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    llr_proto = ev.llr(df, spec["layer"], 1.0)
    preds = predict_all(df, spec, spec["params"])
    y = df.correct.to_numpy(float)
    ll = {k: ob.loglik(y, v) for k, v in preds.items()}
    resamples = list(category_resamples(df, args.n_boot))

    def gain(a, b):
        d = ll[a] - ll[b]
        boots = np.array([d[i].mean() for i in resamples])
        return {"full": a, "base": b, "gain": float(d.mean()),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
                **{f"gain_m{m}": float(d[(df.m == m).to_numpy()].mean()) for m in MS}}

    scores = pd.DataFrame([{"model": k, "test_loglik": float(v.mean()),
                            "test_auroc": float(roc_auc_score(y, preds[k])),
                            **{f"loglik_m{m}": float(v[(df.m == m).to_numpy()].mean())
                               for m in MS}} for k, v in ll.items()])
    gains = pd.DataFrame([gain(a, "order") for a in ll if a != "order"]
                         + [gain("bayesian", "switching"), gain("bayesian", "prototype + order"),
                            gain("bayesian", "simple"),
                            gain("measured prior + order", "bayesian")])
    seq_table = sequence_prior_table(fit_df, df, spec["sequence_prior"])
    prior_first = ob.predict_sequence_prior(spec["sequence_prior"], df.seq, df.label_set)
    cal = []
    if args.fixedctx:
        fx = load_fixedctx(args.fixedctx)
        if set(fx.split) == {"val"}:
            raise SystemExit("--fixedctx in test mode must be a test run")
        cal.append(fixedctx_calibration(fx, spec, oof=False))
    cal.append(main_calibration(df, spec, "main (test)"))
    sdt = (sdt_tables(df, args.theory, tlayer, prior_first, spec["w_prior_removal"],
                      args.n_boot) if args.theory else None)
    orders = order_predictions(df, spec["sequence_prior"])
    ostats = pd.DataFrame(order_fit_stats(orders))
    ro = readout_efficiency(df, args.align) if args.align else None
    ideal = {"selected": float((df.llr > 0).mean()),
             "euclidean_prototype": float((llr_proto > 0).mean())}

    cfg = io.RunConfig(exp="exp1observer", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc or "observer-test", extra=vars(args))
    with io.Run(cfg) as run:
        scores.to_csv(run.path("test_scores.csv"), index=False)
        gains.to_csv(run.path("test_gains.csv"), index=False)
        seq_table.to_csv(run.path("sequence_prior.csv"), index=False)
        pd.DataFrame(cal).to_csv(run.path("calibration.csv"), index=False)
        orders.to_csv(run.path("orders.csv"), index=False)
        ostats.to_csv(run.path("order_stats.csv"), index=False)
        if sdt is not None:
            sdt[0].to_csv(run.path("sdt_pairs.csv"), index=False)
            sdt[1].to_csv(run.path("sdt_summary.csv"), index=False)
        if ro is not None:
            ro.to_csv(run.path("readout_efficiency.csv"), index=False)
        summary = {"exploratory": True, "split": sorted(set(df.split)), "mode": "test",
                   "frozen": not problems, "problems": problems, "frozen_file": FROZEN,
                   "fit_run": spec.get("fit_run"), "ideal_accuracy": ideal,
                   "scores": scores.to_dict("records"), "gains": gains.to_dict("records"),
                   "calibration": cal, "order_stats": ostats.to_dict("records"),
                   "sdt": None if sdt is None else sdt[1].to_dict("records"),
                   "dprime_reliability": None if sdt is None else sdt[2]}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        _report(run, summary, scores, gains, seq_table, pd.DataFrame(cal), sdt, ro,
                f"Observer evaluated on test ({args.model})"
                + ("" if not problems else " - NOT FROZEN"), orders=(orders, ostats))
        print("run dir:", run.dir)


def mode_test_new(args) -> None:
    frozen, problems = frozen_spec_or_exit(args.dry_run)
    info = frozen.get("new_prompt_predictions")
    if not info:
        raise SystemExit("the frozen file holds no predictions for a new prompt set")
    pred = pd.read_csv(io.REPO_ROOT / info["file"])
    df, _ = load_runs(args.behavior, None)
    ps = io.RunConfig.from_yaml(io.REPO_ROOT / args.behavior[0] / "config.yaml").prompt_set
    if io.prompt_set_hash(io.read_jsonl(io.REPO_ROOT / ps)) != info["prompt_set_hash"]:
        problems.append("the behavior run's prompt set is not the one predicted")
    obs = (df.groupby(["m", "seq"]).agg(n_obs=("correct", "size"),
                                        measured_prior=("cf_first", "mean"),
                                        model_logodds=("margin_first", "mean"),
                                        accuracy=("correct", "mean")).reset_index())
    t = pred.merge(obs, on=["m", "seq"], how="inner")
    stats = pd.DataFrame(order_fit_stats(t, "predicted_prior_first",
                                         ("measured_prior", "model_logodds"))
                         + order_fit_stats(t, "predicted_accuracy", ("accuracy",)))
    cfg = io.RunConfig(exp="exp1observer", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc or "observer-new-orders", extra=vars(args))
    with io.Run(cfg) as run:
        t.to_csv(run.path("orders.csv"), index=False)
        stats.to_csv(run.path("order_stats.csv"), index=False)
        run.path("summary.json").write_text(json.dumps(
            {"exploratory": True, "mode": "test-new", "frozen": not problems,
             "problems": problems, "stats": stats.to_dict("records")}, indent=2, default=float))
        lines = [f"# Frozen observer on new label orders ({args.model})", "",
                 ("**Frozen predictions (D-037).**" if not problems else
                  "**NOT FROZEN:** " + "; ".join(problems)), "",
                 stats.round(3).to_markdown(index=False), "",
                 t.round(3).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


def _report(run, summary, models_t, weights_or_gains, seq_table, cal, sdt, ro, title,
            orders=None) -> None:
    def md(x, nd=4):
        return x.round(nd).to_markdown(index=False)

    ia = summary["ideal_accuracy"]
    lines = [f"# {title}", "", "**EXPLORATORY (D-037, T-102).**", ""]
    if summary.get("mode") == "fit":
        sp = summary["spec"]
        lines += [f"Evidence: state {sp['layer']}, shrinkage {sp['lam']}, calibration k = "
                  f"{sp['k']:.4g}. Ideal observer accuracy {ia['selected']:.4f} (Euclidean "
                  f"prototype, Sorscher's learner: {ia['euclidean_prototype']:.4f}). Sequence "
                  f"prior: alpha_trans {sp['sequence_prior']['alpha_trans']}, alpha_label "
                  f"{sp['sequence_prior']['alpha_label']}, R^2 {sp['sequence_prior']['r2']:.3f} "
                  "(val).", "", "## Observers (val, out of fold over category pairs)", "",
                  md(models_t), "", "## Bayesian observer weights (val, category bootstrap)", "",
                  md(weights_or_gains, 4), ""]
    else:
        lines += [("Frozen spec evaluated once." if summary.get("frozen") else
                   "**NOT FROZEN:** " + "; ".join(summary.get("problems", []))),
                  f"Ideal observer accuracy {ia['selected']:.4f} (Euclidean prototype: "
                  f"{ia['euclidean_prototype']:.4f}).", "", "## Observers (test)", "",
                  md(models_t), "", "## Gains (test, category bootstrap)", "",
                  md(weights_or_gains), ""]
    lines += ["## The sequence prior (R^2 of the content-free margin)", "", md(seq_table, 3), "",
              "## Calibration with no extra model runs (accuracy)", "", md(cal, 3), ""]
    if sdt is not None:
        lines += ["## Theory vs model (Spearman within m)", "", md(sdt[1], 3), "",
                  f"Split-half reliability of d' (Spearman-Brown): {sdt[2]}.", ""]
    if orders is not None:
        lines += ["## Label orders: frozen prior vs measured", "", md(orders[1], 3), "",
                  md(orders[0], 3), ""]
    if ro is not None:
        lines += ["## Readout efficiency", "", md(ro, 3), ""]
    run.path("REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:45]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fit", "freeze", "test", "test-new"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--behavior", nargs="+", default=None)
    ap.add_argument("--theory", default=None, help="Exp 1 analysis run (tasks at its layer)")
    ap.add_argument("--knowledge", default="qwen3.5-2b-base")
    ap.add_argument("--fixedctx", default=None, help="fixed-context run (calibration)")
    ap.add_argument("--align", default=None, help="readout-alignment run (efficiency)")
    ap.add_argument("--layers", default="5,7,9,11,13")
    ap.add_argument("--lams", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--fit-runs", nargs="+", default=None, help="freeze: fit runs")
    ap.add_argument("--new-prompts", default=None, help="freeze: a new prompt set to predict")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true",
                    help="test modes: report even if not frozen (labelled NOT FROZEN)")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    if args.mode in ("fit", "test", "test-new") and not args.behavior:
        raise SystemExit("--behavior is required")
    if args.mode == "freeze" and not args.fit_runs:
        raise SystemExit("--fit-runs is required")
    {"fit": mode_fit, "freeze": mode_freeze, "test": mode_test, "test-new": mode_test_new}[
        args.mode](args)


if __name__ == "__main__":
    main()
