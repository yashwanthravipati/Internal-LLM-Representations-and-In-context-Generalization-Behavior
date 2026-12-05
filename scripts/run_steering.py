"""D-031: remove the demo-order direction at the answer position and see whether the model
answers more like the theory (T-044 follow-up). Needs the model: run it on Modal.

    # 1. val: estimate the direction at each candidate state, pick the state
    uv run python scripts/run_steering.py --mode select --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp1_main_val.jsonl
    # 2. test, once: the selected state's direction against the controls
    uv run python scripts/run_steering.py --mode test --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp1_main_test.jsonl --direction-from results/<select run> \
        --theory results/<Exp 1 analysis run>

m = 2 prompts only (where the order effect lives). See analysis/steering.py for the directions.

select (val): category pairs are split at random into an estimation half and a selection half.
On the estimation half, the answer-position states of alternating and blocked prompts give,
per candidate state (--states, default 12-19: where patching recovery rises on val, before the
near-output states) and per label set, the order direction made orthogonal to the
correct-label direction. The order direction is label-specific (on the real model the two
label sets' directions are nearly orthogonal, 2026-12-02 smoke test), so each prompt is
ablated along its own label set's direction, and so are its controls. On the selection half
(every pattern), each order direction is mean-ablated, and so are --n-matched random directions
at the same state matched to its projection variance (on that label set's states, where the
label-set axis has no variance) and orthogonal to the order and correct-label directions. The
selected state maximises the reduction of the order effect (accuracy when the answer continues
the pattern minus when it breaks it) beyond the mean under the matched directions, among the
states where the ablation does not lower accuracy on prompts without a simple pattern by more
than --max-none-drop beyond the matched directions (a damage check: those prompts imply no
label, so removing the order alone should not hurt them). Writes directions.npz and the
selection table.

test: the selected state's direction (from a val select run of the same model) is mean-ablated
on the test prompts (all m = 2 prompts, or a stratified --limit). On --random-limit prompts:
--n-matched variance-matched random directions (the main control), --n-random isotropic ones
(for reference) and the correct-label direction (a positive control: removing it should hurt).
Every direction is ablated to its mean projection over the same reference prompts: the
alternating and blocked prompts of that subset. Reported per condition: accuracy by pattern
answer and the order effect; paired changes from the unablated run; the ablation minus the mean
of the matched controls on the same prompts (the headline contrast); 95% CIs from the category
bootstrap (prompts weighted count(a) * count(b)); with --theory, the theory link at m = 2 (mean
soft error minus Eq. 1 error, and Spearman rho of task soft error with Eq. 1 error). A full test
run (no --limit) needs a clean tree: the test split is looked at once.

Outputs: select: directions.npz, selection.csv, summary.json, REPORT.md. test: prompts.parquet,
conditions.csv, changes.csv, beyond_matched.csv, theory_link.csv, summary.json, REPORT.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis.exp1 import spearman
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.analysis.steering import (
    category_bootstrap,
    matched_random_directions,
    order_direction,
    projection_variance,
    random_directions,
    stack_nonzero,
)
from icl_geometry.behavior.scoring import encode_record, label_token_id
from icl_geometry.models.loading import load_model
from icl_geometry.models.patching import capture_states, patched_label_logps
from icl_geometry.models.steering import ablated_label_logps
from icl_geometry.tasks.prompts import load_domains

PATTERNED = ["continues", "breaks"]


def parse_states(spec: str) -> list[int]:
    lo, hi = (int(v) for v in spec.split("-"))
    return list(range(lo, hi + 1))


def load_prompts(path: str) -> tuple[pd.DataFrame, str]:
    """m = 2 prompts with order columns, and the hash of the whole prompt file."""
    records = io.read_jsonl(io.REPO_ROOT / path)
    p = pd.DataFrame(records)
    p = add_order_columns(p[p.m == 2].reset_index(drop=True))
    first = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    p["correct_first"] = p.correct_label == p.label_set.map(first)
    p["a"] = p.query_attrs.map(lambda q: q["category"])
    p["b"] = [c[1] if c[0] == a else c[0] for c, a in zip(p.category_pair, p.a, strict=True)]
    return p, io.prompt_set_hash(records)


def stratified(df: pd.DataFrame, by: list[str], n: int | None, seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    k = max(1, n // df.groupby(by).ngroups)
    idx = [g.sample(min(k, len(g)), random_state=seed).index for _, g in df.groupby(by)]
    return df.loc[np.concatenate(idx)].reset_index(drop=True)


class Scorer:
    """Encodes prompts once and scores them unablated or with a mean ablation."""

    def __init__(self, lm, df: pd.DataFrame, batch_size: int):
        self.lm, self.bs = lm, batch_size
        enc = [encode_record(lm.tokenizer, t, s) for t, s in zip(df.text, df.query_span,
                                                                 strict=True)]
        self.seqs = [e[0] for e in enc]
        self.dec = [len(s) - 1 for s in self.seqs]
        self.labels = [(label_token_id(lm.tokenizer, c), label_token_id(lm.tokenizer, i))
                       for c, i in zip(df.correct_label, df.incorrect_label, strict=True)]

    def margins(self, state=None, u=None, mean_proj=0.0, idx=None) -> np.ndarray:
        idx = np.arange(len(self.seqs)) if idx is None else np.asarray(idx)
        seqs = [self.seqs[i] for i in idx]
        labs = [self.labels[i] for i in idx]
        if state is None:
            lp = patched_label_logps(self.lm, seqs, labs, [[] for _ in idx], self.bs)
        else:
            lp = ablated_label_logps(self.lm, seqs, labs, [self.dec[i] for i in idx], state, u,
                                     mean_proj, batch_size=self.bs)
        return lp[:, 0] - lp[:, 1]


def order_effect(df: pd.DataFrame, correct: np.ndarray) -> float:
    c = pd.Series(np.asarray(correct, float), index=df.index)
    return float(c[df.pattern_answer == "continues"].mean() - c[df.pattern_answer == "breaks"]
                 .mean())


def accuracy_of(df: pd.DataFrame, correct: np.ndarray, pattern_answer: str) -> float:
    return float(np.asarray(correct, float)[(df.pattern_answer == pattern_answer).to_numpy()]
                 .mean())


def _metric(mm: dict, c: str, what: str) -> float:
    cont, brk = mm[f"{c}:c"] / mm["ic"], mm[f"{c}:b"] / mm["ib"]
    return {"accuracy": mm[f"{c}:all"], "accuracy_continues": cont, "accuracy_breaks": brk,
            "accuracy_none": mm[f"{c}:n"] / mm["in"], "order_effect": cont - brk}[what]


def _columns(g: pd.DataFrame, conds: list[str]) -> dict[str, np.ndarray]:
    ic = (g.pattern_answer == "continues").to_numpy(float)
    ib = (g.pattern_answer == "breaks").to_numpy(float)
    inn = (g.pattern_answer == "none").to_numpy(float)
    cols = {"ic": ic, "ib": ib, "in": inn}
    for c in conds:
        k = (g[f"margin_{c}"] > 0).to_numpy(float)
        cols |= {f"{c}:all": k, f"{c}:c": k * ic, f"{c}:b": k * ib, f"{c}:n": k * inn}
    return cols


METRICS = ("order_effect", "accuracy_breaks", "accuracy_continues", "accuracy_none", "accuracy")


def beyond_matched(g: pd.DataFrame, matched: list[str], n_boot: int, seed: int = 0
                   ) -> pd.DataFrame:
    """The ablation minus the mean of the matched random directions on the same prompts, for
    the order effect and accuracy (all, continues, breaks, none), with 95% CIs from the
    category bootstrap."""
    cols = _columns(g, ["ablated", *matched])

    def diff(mm, what):
        return _metric(mm, "ablated", what) - np.mean([_metric(mm, c, what) for c in matched])

    rows = []
    for what in METRICS:
        est = diff({k: v.mean() for k, v in cols.items()}, what)
        d = category_bootstrap(cols, g.a, g.b, lambda mm, w=what: diff(mm, w), n_boot, seed)
        rows.append({"metric": what, "ablated_minus_matched": est, "n": len(g),
                     "ci_low": float(np.nanpercentile(d, 2.5)),
                     "ci_high": float(np.nanpercentile(d, 97.5))})
    return pd.DataFrame(rows)


def changes_from_unablated(g: pd.DataFrame, c: str, n_boot: int, seed: int = 0) -> list[dict]:
    """Condition c minus unablated on the same prompts, per metric, category-bootstrap CIs."""
    cols = _columns(g, ["unablated", c])
    rows = []
    for what in METRICS:
        def diff(mm, w=what):
            return _metric(mm, c, w) - _metric(mm, "unablated", w)

        d = category_bootstrap(cols, g.a, g.b, diff, n_boot, seed)
        rows.append({"condition": c, "metric": what, "n": len(g),
                     "change": diff({k: v.mean() for k, v in cols.items()}),
                     "ci_low": float(np.nanpercentile(d, 2.5)),
                     "ci_high": float(np.nanpercentile(d, 97.5))})
    return rows


def label_set_directions(h: np.ndarray, est: pd.DataFrame, sets: list[str]) -> dict:
    """Per label set: the order direction (orthogonal to that set's correct-label direction)
    and its statistics, from the estimation prompts of that set. The order direction is
    label-specific ("say the next label of the pattern"), so each label set has its own."""
    out = {}
    for ls in sets:
        m = (est.label_set == ls).to_numpy()
        out[ls] = order_direction(h[m], est.pattern_answer[m], est.correct_first[m])
    return out


def per_prompt(labels: np.ndarray, by_set: dict) -> np.ndarray:
    """Stack each prompt's label-set entry (vectors -> [N, d], scalars -> [N])."""
    return np.stack([np.asarray(by_set[ls]) for ls in labels])


def select(args) -> None:
    df, phash = load_prompts(args.prompt_set)
    if set(df.split) != {"val"}:
        raise SystemExit("select runs on the val split")
    sets = sorted(df.label_set.unique())
    rng = np.random.default_rng(args.seed)
    pairs = np.array(sorted(df.pair.unique()))
    est_pairs = set(rng.choice(pairs, len(pairs) // 2, replace=False))
    est = stratified(df[df.pair.isin(est_pairs) & df.pattern_answer.isin(PATTERNED)],
                     ["label_set", "pattern_answer", "correct_first"], args.n_estimate,
                     args.seed)
    sel = stratified(df[~df.pair.isin(est_pairs)], ["label_set", "pattern_answer"],
                     args.n_select, args.seed)
    states = parse_states(args.states)
    cfg = io.RunConfig(exp="steering", model=args.model, prompt_set=args.prompt_set,
                       desc="select", extra=vars(args) | {
                           "n_estimate_used": len(est), "n_select_used": len(sel),
                           "label_sets": sets, "prompt_set_hash": phash,
                           "splits": sorted(set(df.split))})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        es = Scorer(lm, est, args.batch_size)
        h = capture_states(lm, es.seqs, es.dec, args.batch_size)  # [N, L + 1, d]
        dirs = {s: label_set_directions(h[:, s], est, sets) for s in states}
        est_ls, sel_ls = est.label_set.to_numpy(), sel.label_set.to_numpy()
        iso = random_directions(lm.d_model, args.n_matched, seed=args.seed + 1)
        ss = Scorer(lm, sel, args.batch_size)
        base = ss.margins() > 0
        eff0 = order_effect(sel, base)
        rows = []
        for s in states:
            d = dirs[s]
            ctrl, pv, mv, iv = {}, [], [], []
            for ls in sets:
                hs = h[est_ls == ls, s]
                target = projection_variance(hs, d[ls]["direction"])
                ctrl[ls] = matched_random_directions(
                    hs, target, args.n_matched,
                    exclude=stack_nonzero(d[ls]["direction"], d[ls]["category_direction"]),
                    seed=args.seed + 100 + s)
                pv.append(target)
                mv += [projection_variance(hs, r) for r in ctrl[ls]]
                iv += [projection_variance(hs, r) for r in iso]
            u = per_prompt(sel_ls, {ls: d[ls]["direction"] for ls in sets})
            mp = per_prompt(sel_ls, {ls: d[ls]["mean_proj"] for ls in sets})
            abl = ss.margins(s, u, mp) > 0
            rc = []
            for j in range(args.n_matched):
                r_ls = {ls: ctrl[ls][j] for ls in sets}
                r_mp = {ls: float((h[est_ls == ls, s] @ ctrl[ls][j]).mean()) for ls in sets}
                rc.append(ss.margins(s, per_prompt(sel_ls, r_ls), per_prompt(sel_ls, r_mp)) > 0)
            raw = [d[ls]["raw_direction"] for ls in sets]
            rows.append({
                "state": s, "direction_norm": float(np.mean([d[ls]["norm"] for ls in sets])),
                "cell_cosine": float(np.mean([d[ls]["cell_cosine"] for ls in sets])),
                "category_cosine": float(np.mean([d[ls]["category_cosine"] for ls in sets])),
                "label_set_cosine": float(raw[0] @ raw[1]) if len(raw) == 2 else np.nan,
                "projection_var": float(np.mean(pv)), "matched_var": float(np.mean(mv)),
                "isotropic_var": float(np.mean(iv)),
                "order_effect": order_effect(sel, abl),
                "order_effect_matched": float(np.mean([order_effect(sel, r) for r in rc])),
                "accuracy": float(abl.mean()),
                "accuracy_matched": float(np.mean([r.mean() for r in rc])),
                "breaks_accuracy": accuracy_of(sel, abl, "breaks"),
                "none_accuracy": accuracy_of(sel, abl, "none"),
                "none_accuracy_matched": float(np.mean([accuracy_of(sel, r, "none")
                                                        for r in rc]))})
            print(s, rows[-1], flush=True)
        t = pd.DataFrame(rows)
        t["reduction"] = eff0 - t.order_effect
        t["reduction_beyond_matched"] = t.order_effect_matched - t.order_effect
        t["none_drop_beyond_matched"] = t.none_accuracy_matched - t.none_accuracy
        t["passes_damage_check"] = t.none_drop_beyond_matched <= args.max_none_drop
        t.to_csv(run.path("selection.csv"), index=False)
        pool = t[t.passes_damage_check] if t.passes_damage_check.any() else t
        best = int(pool.loc[pool.reduction_beyond_matched.idxmax(), "state"])

        def arr(key):
            return np.stack([np.stack([dirs[s][ls][key] for ls in sets]) for s in states])

        np.savez(run.path("directions.npz"), states=np.array(states),
                 label_sets=np.array(sets), directions=arr("direction"),
                 raw_directions=arr("raw_direction"),
                 category_directions=arr("category_direction"),
                 mean_proj=arr("mean_proj"), norms=arr("norm"))
        summary = {"exploratory": True, "split": "val", "selected_state": best,
                   "label_sets": sets,
                   "damage_check_passed": bool(t.passes_damage_check.any()),
                   "max_none_drop": args.max_none_drop,
                   "unablated_order_effect": eff0, "unablated_accuracy": float(base.mean()),
                   "unablated_breaks_accuracy": accuracy_of(sel, base, "breaks"),
                   "unablated_none_accuracy": accuracy_of(sel, base, "none"),
                   "n_estimate": len(est), "n_select": len(sel), "states": states}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        check = ("" if summary["damage_check_passed"] else
                 " **No state passed the damage check; the best state overall was taken.**")
        lines = [f"# Order-direction ablation: state selection on val ({args.model})", "",
                 "**D-031, val (exploratory).** Directions estimated per label set on half the "
                 f"category pairs ({len(est)} alternating/blocked prompts), evaluated on the "
                 f"other half ({len(sel)} prompts, every pattern); each prompt is ablated along "
                 f"its own label set's direction. Unablated: accuracy {base.mean():.3f}, order "
                 f"effect {eff0:+.3f}.", "",
                 t.round(4).to_markdown(index=False), "",
                 f"Selected state (largest order-effect reduction beyond {args.n_matched} "
                 "variance-matched random directions, among states whose ablation lowers "
                 "accuracy on prompts without a simple pattern by at most "
                 f"{args.max_none_drop} beyond them): **{best}**.{check} Columns averaged over "
                 "label sets. `category_cosine`: cosine of the raw order direction with the "
                 "correct-label direction (the ablated direction is orthogonal to the latter); "
                 "`label_set_cosine`: cosine of the two label sets' raw order directions; "
                 "`isotropic_var`: projection variance of isotropic random directions, for "
                 "scale.", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


def load_theory(path: str, model: str, split: str) -> pd.DataFrame:
    """Eq. 1 errors at m = 2 at the analysis run's selected layer (checked before any GPU
    work)."""
    d = io.REPO_ROOT / path
    if not (d / "tasks.parquet").exists() or not (d / "summary.json").exists():
        raise SystemExit(f"--theory {path}: no tasks.parquet / summary.json")
    cfg = io.RunConfig.from_yaml(d / "config.yaml")
    if cfg.model != model:
        raise SystemExit(f"--theory {path} is a run of {cfg.model}, not {model}")
    layer = json.loads((d / "summary.json").read_text())["selected_layer"]
    th = pd.read_parquet(d / "tasks.parquet")
    th = th[(th.split == split) & (th.layer == layer) & (th.m == 2)]
    if th.empty:
        raise SystemExit(f"--theory {path}: no m = 2 {split} tasks at layer {layer}")
    return th[["a", "b", "theory_error"]]


def test(args) -> None:
    src = io.REPO_ROOT / args.direction_from
    io.require_val_source(args.direction_from, args.model, "--direction-from")
    if io.RunConfig.from_yaml(src / "config.yaml").extra.get("mode") != "select":
        raise SystemExit(f"{args.direction_from} is not a select run")
    best = json.loads((src / "summary.json").read_text())["selected_state"]
    npz = np.load(src / "directions.npz")
    k = int(np.flatnonzero(npz["states"] == best)[0])
    sets = [str(x) for x in npz["label_sets"]]
    u = {ls: npz["directions"][k, j] for j, ls in enumerate(sets)}
    u_cat = {ls: npz["category_directions"][k, j] for j, ls in enumerate(sets)}
    df, phash = load_prompts(args.prompt_set)
    if "val" in set(df.split):
        raise SystemExit("test mode does not run on val prompts")
    if not set(df.label_set) <= set(sets):
        raise SystemExit(f"label sets {sorted(set(df.label_set) - set(sets))} have no direction")
    th = load_theory(args.theory, args.model, df.split.iloc[0]) if args.theory else None
    if args.limit is None and io.git_state()["dirty"] is not False:
        raise SystemExit("a full test run needs a clean, committed tree (the test split is "
                         "looked at once); use --limit for a smoke test")
    df = stratified(df, ["label_set", "pattern_answer"], args.limit, args.seed)
    cfg = io.RunConfig(exp="steering", model=args.model, prompt_set=args.prompt_set,
                       desc="test", extra=vars(args) | {
                           "state": best, "n_prompts": len(df), "label_sets": sets,
                           "prompt_set_hash": phash, "splits": sorted(set(df.split))})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        sc = Scorer(lm, df, args.batch_size)
        ridx = stratified(df.reset_index(), ["label_set", "pattern_answer"], args.random_limit,
                          args.seed)["index"].to_numpy()
        h = capture_states(lm, [sc.seqs[i] for i in ridx], [sc.dec[i] for i in ridx],
                           args.batch_size)[:, best]
        sub_ls = df.label_set.to_numpy()[ridx]
        # one reference population per label set for every direction: the patterned prompts
        # of the control subset
        patterned = df.pattern_answer.to_numpy()[ridx] != "none"
        ref = {ls: h[(sub_ls == ls) & patterned] for ls in sets if (sub_ls == ls).any()}
        live = sorted(ref)
        matched = {ls: matched_random_directions(
            h[sub_ls == ls], projection_variance(h[sub_ls == ls], u[ls]), args.n_matched,
            exclude=stack_nonzero(u[ls], u_cat[ls]), seed=args.seed + 8) for ls in live}
        iso = random_directions(lm.d_model, args.n_random, seed=args.seed + 7)
        controls = [(f"matched_{j}", {ls: matched[ls][j] for ls in live})
                    for j in range(args.n_matched)]
        controls += [(f"random_{j}", {ls: iso[j] for ls in live}) for j in range(args.n_random)]
        controls += [("category", {ls: u_cat[ls] for ls in live})]

        def ablate(by_set: dict, rows: np.ndarray | None = None) -> np.ndarray:
            labels = df.label_set.to_numpy() if rows is None else df.label_set.to_numpy()[rows]
            mp = {ls: float((ref[ls] @ by_set[ls]).mean()) for ls in live}
            return sc.margins(best, per_prompt(labels, by_set), per_prompt(labels, mp),
                              idx=rows)

        def pvar(by_set: dict) -> float:
            return float(np.mean([projection_variance(h[sub_ls == ls], by_set[ls])
                                  for ls in live]))

        pv = {"ablated": pvar({ls: u[ls] for ls in live})} | {c: pvar(r) for c, r in controls}
        out = df[["prompt_id", "a", "b", "pair", "label_set", "pattern", "pattern_answer"]].copy()
        out["margin_unablated"] = sc.margins()
        out["margin_ablated"] = ablate({ls: u[ls] for ls in live})
        for c, r in controls:
            m = np.full(len(df), np.nan)
            m[ridx] = ablate(r, ridx)
            out[f"margin_{c}"] = m
        io.write_parquet(out, run.path("prompts.parquet"))

        conds = [c.removeprefix("margin_") for c in out if c.startswith("margin_")]
        crow, chg = [], []
        for c in conds:
            ok = out[f"margin_{c}"].notna().to_numpy()
            g = out[ok]
            corr = (g[f"margin_{c}"] > 0).to_numpy(float)
            row = {"condition": c, "n": int(ok.sum()), "projection_var": pv.get(c, np.nan),
                   "accuracy": corr.mean(), "order_effect": order_effect(g, corr)}
            for pa in ("continues", "breaks", "none"):
                row[f"accuracy_{pa}"] = accuracy_of(g, corr, pa)
            crow.append(row)
            if c != "unablated":
                chg += changes_from_unablated(g, c, args.n_boot, args.seed)
        crow, chg = pd.DataFrame(crow), pd.DataFrame(chg)
        crow.to_csv(run.path("conditions.csv"), index=False)
        chg.to_csv(run.path("changes.csv"), index=False)
        sub = out.iloc[ridx]
        mnames = [c for c, _ in controls if c.startswith("matched")]
        beyond = beyond_matched(sub, mnames, args.n_boot, args.seed)
        beyond.to_csv(run.path("beyond_matched.csv"), index=False)
        sub_acc = {c: {pa: accuracy_of(sub, (sub[f"margin_{c}"] > 0).to_numpy(), pa)
                       for pa in ("continues", "breaks", "none")}
                   for c in ("unablated", "ablated")}

        link = None
        if th is not None:
            rows = []
            for c in ("unablated", "ablated"):
                t = out.assign(soft=1 / (1 + np.exp(out[f"margin_{c}"])))
                t = t.groupby(["a", "b"]).soft.mean().reset_index().merge(th, on=["a", "b"])
                rows.append({"condition": c, "n_tasks": len(t),
                             "mean_soft_error": float(t.soft.mean()),
                             "mean_theory_error": float(t.theory_error.mean()),
                             "gap": float((t.soft - t.theory_error).mean()),
                             "rho_theory": spearman(t.theory_error, t.soft)})
            link = pd.DataFrame(rows)
            link.to_csv(run.path("theory_link.csv"), index=False)
        summary = {"exploratory": True, "split": sorted(set(df.split)), "state": best,
                   "label_sets": sets, "direction_from": args.direction_from,
                   "n_prompts": len(df), "n_control_prompts": len(ridx),
                   "reference": "patterned prompts of the control subset, per label set",
                   "accuracy_on_control_subset": sub_acc,
                   "conditions": crow.to_dict("records"), "changes": chg.to_dict("records"),
                   "beyond_matched": beyond.to_dict("records"),
                   "theory_link": None if link is None else link.to_dict("records")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        lines = [f"# Order-direction ablation on {', '.join(summary['split'])} ({args.model})", "",
                 f"**D-031 (exploratory).** State {best} from `{args.direction_from}` (val); "
                 "each prompt ablated along its own label set's direction. "
                 f"{len(df)} m = 2 prompts; on {len(ridx)} of them: {args.n_matched} "
                 f"variance-matched and {args.n_random} isotropic random directions and the "
                 "correct-label direction (positive control). 95% CIs: category bootstrap.", "",
                 crow.round(3).to_markdown(index=False), "",
                 "Order-direction ablation minus the mean of the matched random directions "
                 f"(same {len(ridx)} prompts):", "",
                 beyond.round(3).to_markdown(index=False), "",
                 "Change from the unablated run (same prompts):", "",
                 chg.round(3).to_markdown(index=False), ""]
        if link is not None:
            lines += ["Theory link at m = 2 (task soft error vs Eq. 1 error):", "",
                      link.round(3).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["select", "test"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-set", required=True)
    ap.add_argument("--states", default="12-19", help="select: candidate states")
    ap.add_argument("--n-estimate", type=int, default=4000)
    ap.add_argument("--n-select", type=int, default=3000)
    ap.add_argument("--n-matched", type=int, default=3,
                    help="variance-matched random directions (the control)")
    ap.add_argument("--max-none-drop", type=float, default=0.02,
                    help="select: damage check on prompts without a simple pattern")
    ap.add_argument("--n-random", type=int, default=3,
                    help="test: isotropic random directions (for reference)")
    ap.add_argument("--direction-from", default=None, help="test: a val select run")
    ap.add_argument("--theory", default=None, help="test: Exp 1 analysis run")
    ap.add_argument("--limit", type=int, default=None, help="test: stratified prompt sample")
    ap.add_argument("--random-limit", type=int, default=6000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "test" and not args.direction_from:
        raise SystemExit("--mode test needs --direction-from")
    (select if args.mode == "select" else test)(args)


if __name__ == "__main__":
    main()
