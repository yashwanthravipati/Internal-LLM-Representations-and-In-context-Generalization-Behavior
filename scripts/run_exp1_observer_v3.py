"""Observer v3: the D-037 observer plus a stimulus-specific prior (D-041; EXPLORATORY). No model
is run.

    # 0. the val comparison of candidate improvements (D-041; writes a results dir)
    uv run python scripts/run_exp1_observer_v3.py --mode explore \
        --behavior results/<val behavior> --nodemo results/<val no-demo run> \
        --theory results/<Exp 1 analysis run>
    # 1. fit on val and freeze (writes configs/observer_v3_frozen.yaml; commit it before step 2)
    uv run python scripts/run_exp1_observer_v3.py --mode freeze \
        --behavior results/<val behavior> --nodemo results/<val no-demo run>
    # 2. test once on held-out prompts (refuses unless the frozen file is committed, tree clean)
    uv run python scripts/run_exp1_observer_v3.py --mode test --nodemo results/<test no-demo run> \
        --behavior results/<test behavior> [--behavior results/<70-order behavior> ...]

D-040 showed the observer's evidence term misses part of what drives the model. On val, neither
a leaky (recency-weighted) nor an exemplar evidence term, nor extra layers, nor an evidence x
prior interaction, nor a second prior timescale helped (DECISIONS D-041). What did help is a term
for each item's own pull toward a label word, measured in a separate no-demo prompt ("Next
line:\\n<item> ->"): the model's log-odds of the first label word over the second there, the
item's lean. It is the analogue of a stimulus-specific response bias measured in a baseline
session before any training.

    v3: logit P(correct) = v1 terms (D-037 Bayesian observer: DBM prior T, L and evidence E per m,
        label and m intercepts) + w_q,m * s * lean(query item) + w_d,m * s * sum_demos lean(item)

with s = +1 when the correct label is the first word of the label set (so both lean terms are
signed toward the correct label). Its baseline, v1-refit, is the same observer without the two
lean terms, fitted on the same val prompts. The no-demo runs cover the foo/bar label set only,
so v3 is fitted and tested on foo/bar prompts.

Test criteria (fixed at freeze): per held-out behavior run, v3's mean per-prompt log-likelihood
minus v1-refit's, with a 95% category-bootstrap interval (categories drawn with replacement,
prompt of task (a, b) weighted count(a) * count(b)) above 0.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd
import run_exp1_observer as ro
import yaml
from run_exp1_lens_observer import json_safe
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from icl_geometry import io
from icl_geometry.analysis import lens_profile as lp
from icl_geometry.analysis import observer as ob

FROZEN = "configs/observer_v3_frozen.yaml"
MODEL = "Qwen/Qwen3.5-2B-Base"
LABEL_SET = "foo_bar"


def item_leans(nodemo: str) -> pd.Series:
    """Per item, the model's log-odds of the label set's first word over the second after
    "<item> ->" with no demos (mean over the run's prompts of that item)."""
    run = io.REPO_ROOT / nodemo
    b = pd.read_parquet(run / "behavior.parquet")
    ps = io.RunConfig.from_yaml(run / "config.yaml").prompt_set
    p = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / ps))
    if set(p.label_set) != {LABEL_SET}:
        raise SystemExit(f"{nodemo}: expected only {LABEL_SET} prompts")
    first = ro.load_domains()["label_sets"][LABEL_SET][0]
    b = b.merge(p[["prompt_id", "query_item", "correct_label"]], on="prompt_id",
                validate="one_to_one")
    lean = np.where(b.correct_label == first, b.margin, -b.margin)
    return pd.Series(lean, index=b.query_item).groupby(level=0).mean()


def lean_features(df: pd.DataFrame, lean: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(query lean, summed demo lean), both signed toward the correct label."""
    missing = sorted((set(df.query_item) | {d["item"] for ds in df.demos for d in ds})
                     - set(lean.index))
    if missing:
        raise SystemExit(f"{len(missing)} items have no no-demo lean (e.g. {missing[:3]})")
    s = df.sign.to_numpy()
    q = s * df.query_item.map(lean).to_numpy(float)
    d = s * np.array([sum(lean[x["item"]] for x in ds) for ds in df.demos])
    return q, d


def frame(behavior: str, spec: dict, lean: pd.Series) -> tuple[pd.DataFrame, dict]:
    df, _ = ro.load_runs([behavior], None)
    df = df[df.label_set == LABEL_SET].reset_index(drop=True)
    ev = ro.Evidence(MODEL, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    f = ro.features(df, spec)
    f["QL"], f["DL"] = lean_features(df, lean)
    return df, f


def design(name: str, f: dict) -> np.ndarray:
    """v1-refit: the D-037 Bayesian design; v3: plus the two lean terms per m."""
    X = ro.design("bayesian", f)
    if name == "v1-refit":
        return X
    if name == "v3":
        return np.column_stack([X, *[f[k] * f[f"m{m}"] for k in ("QL", "DL") for m in ro.MS]])
    raise ValueError(name)


V3_EXTRA = [f"w_{k}_m{m}" for k in ("query_lean", "demo_lean") for m in ro.MS]


def oof_loglik(df: pd.DataFrame, f: dict, name: str, n_folds: int = 5) -> np.ndarray:
    y = df.correct.to_numpy(float)
    X = design(name, f)
    p = np.empty(len(y))
    for tr, te in GroupKFold(n_splits=n_folds).split(df, y, df.pair):
        p[te] = expit(X[te] @ ob.fit_logistic(X[tr], y[tr]))
    return ob.loglik(y, p)


def gain_ci(df: pd.DataFrame, gain: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Mean per-prompt gain and its category-bootstrap interval."""
    codes, ta, tb, cats = lp.task_codes(df.a, df.b)
    s = np.bincount(codes, gain, len(ta))
    n = np.bincount(codes, minlength=len(ta)).astype(float)
    W = lp.category_weights(ta, tb, len(cats), n_boot, seed)
    d = (W @ s) / (W @ n)
    return {"gain": float(gain.mean()), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "n_prompts": len(gain)}


def mode_freeze(args) -> None:
    frozen, _ = ro.frozen_spec_or_exit(dry_run=True)
    spec = frozen["models"][MODEL]
    lean = item_leans(args.nodemo)
    df, f = frame(args.behavior, spec, lean)
    if set(df.split) != {"val"}:
        raise SystemExit("freeze fits on val")
    y = df.correct.to_numpy(float)
    params = {n: ob.fit_logistic(design(n, f), y).tolist() for n in ("v1-refit", "v3")}
    oof = {n: oof_loglik(df, f, n) for n in ("v1-refit", "v3")}
    val_gain = gain_ci(df, oof["v3"] - oof["v1-refit"], args.n_boot)
    w = dict(zip(V3_EXTRA, params["v3"][-len(V3_EXTRA):], strict=True))
    out = {"frozen": True, "decision": "D-041", "model": MODEL, "label_set": LABEL_SET,
           "base_spec": "configs/observer_frozen.yaml (D-037, 2B)", "fit_behavior": args.behavior,
           "fit_nodemo": args.nodemo, "params": params, "lean_weights": w,
           "val_oof_gain": val_gain, "n_val_prompts": len(df), "n_items_with_lean": len(lean),
           "criterion": "per held-out behavior run: mean per-prompt log-likelihood of v3 minus "
                        "v1-refit, 95% category-bootstrap CI above 0"}
    (io.REPO_ROOT / FROZEN).write_text(
        "# D-041: observer v3 (the D-037 observer plus each item's no-demo label lean), fitted on "
        "val (run_exp1_observer_v3.py --mode freeze).\n# Commit before --mode test.\n"
        + yaml.safe_dump(json_safe(out), sort_keys=False))
    print(json.dumps(json_safe({"lean_weights": w, "val_oof_gain": val_gain}), indent=2))
    print(f"wrote {FROZEN}; commit it before the test")


def committed_problems() -> list[str]:
    p = io.REPO_ROOT / FROZEN
    head = subprocess.run(["git", "show", f"HEAD:{FROZEN}"], cwd=io.REPO_ROOT,
                          capture_output=True, text=True)
    problems = []
    if not p.exists() or head.returncode or head.stdout != p.read_text():
        problems.append(f"{FROZEN} is not committed as it stands")
    if io.git_state()["dirty"] is not False:
        problems.append("the tree is not clean")
    return problems


def mode_test(args) -> None:
    problems = committed_problems()
    if problems and not args.dry_run:
        raise SystemExit("refusing the test: " + "; ".join(problems)
                         + " (--dry-run reports anyway, labelled NOT FROZEN)")
    fz = yaml.safe_load((io.REPO_ROOT / FROZEN).read_text())
    frozen, _ = ro.frozen_spec_or_exit(dry_run=True)
    spec = frozen["models"][MODEL]
    lean = item_leans(args.nodemo)
    rows, per_m = [], []
    for run in args.behavior:
        df, f = frame(run, spec, lean)
        if "val" in set(df.split):
            raise SystemExit(f"{run} is a val run")
        y = df.correct.to_numpy(float)
        p = {n: expit(design(n, f) @ np.asarray(fz["params"][n])) for n in ("v1-refit", "v3")}
        ll = {n: ob.loglik(y, v) for n, v in p.items()}
        g = gain_ci(df, ll["v3"] - ll["v1-refit"], args.n_boot)
        err = 1 - y
        auc = {n: float(roc_auc_score(err, 1 - v)) if 0 < err.sum() < len(err) else None
               for n, v in p.items()}
        rows.append({"behavior": run, **g, "met": bool(g["ci_low"] > 0),
                     "loglik_v1_refit": float(ll["v1-refit"].mean()),
                     "loglik_v3": float(ll["v3"].mean()),
                     "auroc_errors_v1_refit": auc["v1-refit"], "auroc_errors_v3": auc["v3"]})
        for m in sorted(set(df.m)):
            k = (df.m == m).to_numpy()
            per_m.append({"behavior": run, "m": int(m),
                          **gain_ci(df[k].reset_index(drop=True), (ll["v3"] - ll["v1-refit"])[k],
                                    args.n_boot)})
    t, tm = pd.DataFrame(rows), pd.DataFrame(per_m)
    cfg = io.RunConfig(exp="exp1observerv3", model=MODEL, prompt_set=",".join(args.behavior),
                       desc=args.desc or "observer-v3-test", extra=vars(args))
    with io.Run(cfg) as run:
        t.to_csv(run.path("gains.csv"), index=False)
        tm.to_csv(run.path("gains_by_m.csv"), index=False)
        summary = {"exploratory": True, "decision": "D-041", "frozen": not problems,
                   "problems": problems, "criterion": fz["criterion"], "results": rows,
                   "by_m": per_m, "lean_weights": fz["lean_weights"],
                   "val_oof_gain": fz["val_oof_gain"], "git": io.git_state()}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        tag = "" if not problems else " **NOT FROZEN (dry run): " + "; ".join(problems) + "**"
        lines = [f"# Observer v3 on held-out prompts (D-041){tag}", "",
                 f"Criterion: {fz['criterion']}.", "",
                 t.round(5).to_markdown(index=False), "", "By m:", "",
                 tm.round(5).to_markdown(index=False), "",
                 f"Lean weights (val): {json.dumps(json_safe(fz['lean_weights']))}.", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


# ---------------------------------------------------------------------------
# The val comparison of candidate improvements (D-041)
# ---------------------------------------------------------------------------


def demo_geometry(df: pd.DataFrame, R: np.ndarray, pos: dict) -> dict:
    """Per m: row indices, each demo's class sign (+1: the query's category) in prompt order,
    its dot product with the query, the demos' Gram matrix and squared distances to the query."""
    out = {}
    for m in sorted(set(df.m)):
        idx = np.flatnonzero(df.m.to_numpy() == m)
        g = df.iloc[idx]
        rows = np.array([[pos[d["item"]] for d in ds] for ds in g.demos])
        cls = np.array([[1.0 if d["category"] == a else -1.0 for d in ds]
                        for ds, a in zip(g.demos, g.a, strict=True)])
        X, D = R[np.array([pos[i] for i in g.query_item])], R[rows]
        dots = np.einsum("nkd,nd->nk", D, X)
        G = np.einsum("nkd,njd->nkj", D, D)
        d2 = (X * X).sum(1)[:, None] - 2 * dots + np.einsum("nkk->nk", G)
        out[int(m)] = {"idx": idx, "cls": cls, "dots": dots, "G": G, "d2": d2}
    return out


def leaky_prototype(n: int, geo: dict, lam: float) -> np.ndarray:
    """Prototype margin toward the query's category with demo weights lam^(distance from the
    query in demos; the last demo weighs 1). lam = 1: the Euclidean prototype."""
    out = np.empty(n)
    for g in geo.values():
        k = g["cls"].shape[1]
        w = lam ** (k - 1 - np.arange(k))[None, :] * np.ones_like(g["cls"])
        res = 0.0
        for sgn in (1.0, -1.0):
            wa = w * (g["cls"] == sgn)
            W = wa.sum(1)
            res = res + sgn * ((wa * g["dots"]).sum(1) / W
                               - np.einsum("nk,nkj,nj->n", wa, g["G"], wa) / W ** 2 / 2)
        out[g["idx"]] = res
    return out


def exemplar(n: int, geo: dict, beta: float, scale: float) -> np.ndarray:
    """Summed-similarity (exemplar) log-odds toward the query's category: log sum_a
    exp(-beta d^2 / scale) - log sum_b (...)."""
    out = np.empty(n)
    for g in geo.values():
        sim = -beta * g["d2"] / scale
        out[g["idx"]] = (logsumexp(np.where(g["cls"] > 0, sim, -np.inf), 1)
                         - logsumexp(np.where(g["cls"] < 0, sim, -np.inf), 1))
    return out


def per_m_std(v: np.ndarray, geo: dict) -> np.ndarray:
    v = v.copy()
    for g in geo.values():
        v[g["idx"]] /= v[g["idx"]].std()
    return v


def mode_explore(args) -> None:
    t0 = time.time()
    frozen, _ = ro.frozen_spec_or_exit(dry_run=True)
    spec = frozen["models"][MODEL]
    df, _ = ro.load_runs([args.behavior], args.theory)
    if set(df.split) != {"val"}:
        raise SystemExit("explore runs on val")
    ev = ro.Evidence(MODEL, spec["knowledge"], [df])
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    f = ro.features(df, spec)
    y = df.correct.to_numpy(float)
    folds = list(GroupKFold(n_splits=5).split(df, y, df.pair))

    def oof(X, rows=None):
        rows = np.arange(len(y)) if rows is None else rows
        p = np.full(len(y), np.nan)
        for tr, te in folds:
            tr, te = np.intersect1d(tr, rows), np.intersect1d(te, rows)
            p[te] = expit(X[te] @ ob.fit_logistic(X[tr], y[tr]))
        return float(ob.loglik(y[rows], p[rows]).mean())

    def pm(v):
        return [v * f[f"m{m}"] for m in ro.MS]

    def with_E(E):
        return ro.design("bayesian", {**f, "E": E})

    B = ro.design("bayesian", f)
    base = oof(B)
    geo = demo_geometry(df, ev.R(spec["layer"]), ev.pos)
    scale = float(np.median(np.concatenate([g["d2"].ravel() for g in geo.values()])))
    rows = []

    def add(family, param, X, rows_=None, base_=base):
        rows.append({"family": family, "param": str(param), "oof_gain": oof(X, rows_) - base_,
                     "prompts": "foo_bar" if rows_ is not None else "all"})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)

    for lam in (0.25, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5):
        add("leaky prototype evidence (replaces E)", lam,
            with_E(per_m_std(leaky_prototype(len(df), geo, lam), geo)))
    for beta in (0.5, 1, 2, 4, 8):
        add("exemplar evidence (replaces E)", beta,
            with_E(per_m_std(exemplar(len(df), geo, beta, scale), geo)))
    add("evidence x |prior|", "", np.column_stack([B, *pm(f["E"] * np.abs(f["prior_first"]))]))
    s = df.sign.to_numpy()
    for at, al in ((0.44, 0.6), (0.5, 0.5), (0.7, 0.3), (0.3, 0.9)):
        F2 = ob.sequence_prior_features(df.seq, at, al)
        add("second prior timescale", (at, al),
            np.column_stack([B, *[v for j in (0, 1) for v in pm(s * F2[:, j])]]))
    for layers in ((5,), (9,), (11,), (13,), (5, 9, 11, 13)):
        extra = []
        for layer in layers:
            e = ev.llr(df, layer, 1.0)
            extra += pm(e / e.std())
        add("extra layers of neutral evidence", layers, np.column_stack([B, *extra]))
    add("Eq. 1 SNR", "", np.column_stack([B, *pm(np.nan_to_num(df.snr.to_numpy(float)))]))
    fb = np.flatnonzero((df.label_set == LABEL_SET).to_numpy())
    lean = item_leans(args.nodemo)
    sub = df.iloc[fb]
    q, d = np.zeros(len(df)), np.zeros(len(df))
    q[fb], d[fb] = lean_features(sub, lean)
    base_fb = oof(B, fb)
    add("item lean: query", "", np.column_stack([B, *pm(q)]), fb, base_fb)
    add("item lean: query + demos (v3)", "", np.column_stack([B, *pm(q), *pm(d)]), fb, base_fb)
    t = pd.DataFrame(rows)
    cfg = io.RunConfig(exp="exp1observerv3", model=MODEL, prompt_set=args.behavior,
                       desc=args.desc or "observer-v3-explore", extra=vars(args))
    with io.Run(cfg) as run:
        t.to_csv(run.path("candidates.csv"), index=False)
        summary = {"exploratory": True, "split": "val", "decision": "D-041",
                   "base_oof_loglik": base, "base_oof_loglik_foo_bar": base_fb,
                   "candidates": rows, "git": io.git_state()}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        lines = ["# Candidate improvements to the observer (val, D-041)", "",
                 "Gain in mean out-of-fold log-likelihood per prompt (5 folds over category "
                 "pairs) over the D-037 Bayesian design refitted the same way "
                 f"({base:.5f}; foo/bar prompts {base_fb:.5f}).", "",
                 t.round(5).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["explore", "freeze", "test"])
    ap.add_argument("--behavior", action="append", required=True,
                    help="freeze: the val behavior run; test: held-out behavior runs (repeat)")
    ap.add_argument("--nodemo", required=True, help="the no-demo run of the same split")
    ap.add_argument("--theory", default=None, help="explore: Exp 1 analysis run (for the SNR)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    if args.mode in ("explore", "freeze"):
        if len(args.behavior) != 1:
            raise SystemExit(f"{args.mode} takes one val behavior run")
        args.behavior = args.behavior[0]
        (mode_explore if args.mode == "explore" else mode_freeze)(args)
    else:
        mode_test(args)


if __name__ == "__main__":
    main()
