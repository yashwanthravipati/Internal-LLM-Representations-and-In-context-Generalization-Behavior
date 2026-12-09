"""D-040: knock out the components that write the label-order habit into the answer position (an
LLM analogue of Akrami et al. 2018's PPC inactivation) and test whether the model then answers
more from the category evidence. Needs the model: run it on Modal.

    # 1. val: scan every component alone, rank the habit carriers, choose the set size
    uv run python scripts/run_ablation.py --mode select --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp1_main_val.jsonl
    # 2. test, once: the selected set against random sets matched in kind and write size
    uv run python scripts/run_ablation.py --mode test --model Qwen/Qwen3.5-2B-Base \
        --prompt-set data/prompts/exp1_main_test.jsonl --select-from results/<select run> \
        --theory results/<Exp 1 analysis run>

m = 2 prompts only (where the habit lives). The intervention is in models/ablation.py (mean
ablation of one head's or MLP's write at the answer token), the scores and rules in
analysis/ablation.py.

select (val): category pairs are split at random into a scan half and a selection half.
* Scan half (--n-scan prompts, stratified by label set and pattern answer): every component's
  value at the answer token is captured, and its reference is its mean per label set over these
  prompts. Each component is mean-ablated alone; its order push, evidence and none scores, and
  its write size (for matching controls), go to components.csv, the per-prompt changes to
  scan.npz. Habit carriers: components with a negative order push, ranked by it.
* Selection half (--n-select prompts, every pattern; the scan half's reference means): the top k
  carriers ablated jointly for each k in --ks, and --n-matched random sets per k with the same
  kinds and similar write sizes, drawn from the components outside the ranked list
  (`draw_matched`). The selected k has the largest order-effect reduction beyond the matched
  sets among the k whose accuracy drop on prompts without a simple pattern, beyond them, is at
  most --max-none-drop (`choose_k`). --n-test-matched control sets for the test are drawn here,
  so the test's controls are fixed before it runs.

test: the selected set and the pre-drawn controls from a val select run. Reference means per
label set from the --random-limit control subset of the test prompts (every pattern). All m = 2
prompts unablated and with the set ablated; the control subset with each control set and with
each exploratory set of --extra-sets (the `extra_sets` mapping of the frozen file, fixed on val,
D-040; e.g. the strongest evidence carriers as a double-dissociation check). Reported
as D-031: accuracy by pattern answer and the order effect; changes from unablated; the set
minus the mean of the matched sets on the same prompts (the headline contrast); 95% CIs from the
category bootstrap; with --theory, the gap to Eq. 1's error; plus the order push and evidence
of the ablation. A full test run (no --limit) needs a clean tree: the test split is looked at
once.

Outputs: select: components.csv, scan.npz, selection.csv, select_prompts.parquet,
summary.json, REPORT.md. test: prompts.parquet, conditions.csv, changes.csv,
beyond_matched.csv, theory_link.csv, summary.json, REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import run_steering as rs

from icl_geometry import io
from icl_geometry.analysis.ablation import (
    choose_k,
    draw_matched,
    push_and_evidence,
    rank_habit,
    rank_pure,
)
from icl_geometry.analysis.exp1 import spearman
from icl_geometry.models.ablation import (
    Component,
    ablated_label_logps,
    capture_components,
    components,
    label_set_means,
    write_size,
)
from icl_geometry.models.loading import load_model

KEEP = ["prompt_id", "a", "b", "pair", "label_set", "pattern", "pattern_answer", "correct_first"]


def margins(lm, sc: rs.Scorer, means: dict[Component, dict] | None = None,
            idx: np.ndarray | None = None, labels: np.ndarray | None = None) -> np.ndarray:
    """Margins toward the correct label of prompts `idx` of scorer `sc`, with each component in
    `means` set to its label-set mean (labels[i]: prompt i's label set)."""
    idx = np.arange(len(sc.seqs)) if idx is None else np.asarray(idx)
    values = {c: np.stack([m[ls] for ls in labels[idx]]).astype(np.float32)
              for c, m in (means or {}).items()}
    lp = ablated_label_logps(lm, [sc.seqs[i] for i in idx], [sc.labels[i] for i in idx],
                             [sc.dec[i] for i in idx], values, sc.bs)
    return lp[:, 0] - lp[:, 1]


def condition_row(df: pd.DataFrame, margin: np.ndarray) -> dict:
    corr = np.asarray(margin) > 0
    row = {"accuracy": float(corr.mean()), "order_effect": rs.order_effect(df, corr)}
    for pa in ("continues", "breaks", "none"):
        row[f"accuracy_{pa}"] = rs.accuracy_of(df, corr, pa)
    return row


def select(args) -> None:
    df, phash = rs.load_prompts(args.prompt_set)
    if set(df.split) != {"val"}:
        raise SystemExit("select runs on the val split")
    rng = np.random.default_rng(args.seed)
    pairs = np.array(sorted(df.pair.unique()))
    scan_pairs = set(rng.choice(pairs, len(pairs) // 2, replace=False))
    scan = rs.stratified(df[df.pair.isin(scan_pairs)], ["label_set", "pattern_answer"],
                         args.n_scan, args.seed)
    sel = rs.stratified(df[~df.pair.isin(scan_pairs)], ["label_set", "pattern_answer"],
                        args.n_select, args.seed)
    ks = sorted({int(k) for k in args.ks.split(",")})
    smoke = args.max_components is not None
    prev = None
    if args.scan_from:  # reuse a val select run's scan: same prompts, scores and sizes
        prev = io.REPO_ROOT / args.scan_from
        io.require_val_source(args.scan_from, args.model, "--scan-from")
        pe_ = io.RunConfig.from_yaml(prev / "config.yaml").extra
        same = {k: pe_.get(k) == getattr(args, k) for k in ("prompt_set", "seed", "n_scan")}
        if not all(same.values()) or pe_.get("max_components") is not None:
            raise SystemExit(f"--scan-from {args.scan_from} scanned other prompts: {same}")
        # our own file; prompt ids were saved as an object array before 2026-12-09 22:00
        if list(np.load(prev / "scan.npz", allow_pickle=True)["prompt_ids"]) != list(
                scan.prompt_id):
            raise SystemExit(f"--scan-from {args.scan_from}: the scan prompts differ")
    desc = "select" + ("-smoke" if smoke else "") + ("" if args.ranking == "push" else
                                                     f"-{args.ranking}")
    cfg = io.RunConfig(exp="ablation", model=args.model, prompt_set=args.prompt_set,
                       desc=desc, extra=vars(args) | {
                           "n_scan_used": len(scan), "n_select_used": len(sel),
                           "prompt_set_hash": phash, "splits": sorted(set(df.split))})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        comps = components(lm)[: args.max_components]
        byname = {c.name: c for c in comps}
        t0 = time.time()
        sc = rs.Scorer(lm, scan, args.batch_size)
        ls_scan = scan.label_set.to_numpy()
        vals = capture_components(lm, sc.seqs, sc.dec, comps, args.batch_size)
        everyone = np.ones(len(scan), bool)
        means = {c: label_set_means(vals[c], ls_scan, everyone) for c in comps}
        sizes = {c: write_size(lm, c, vals[c], means[c], ls_scan) for c in comps}
        del vals
        m0 = margins(lm, sc, labels=ls_scan)
        D = np.zeros((len(comps), len(scan)), np.float32)
        if prev is not None:
            npz = np.load(prev / "scan.npz", allow_pickle=True)
            if list(npz["names"]) != [c.name for c in comps]:
                raise SystemExit(f"--scan-from {args.scan_from} scanned other components")
            if not np.allclose(npz["margin_unablated"], m0, atol=1e-3):
                raise SystemExit(f"--scan-from {args.scan_from}: unablated margins differ")
            D[:] = npz["delta"]
        for j, c in enumerate(comps if prev is None else []):
            D[j] = margins(lm, sc, {c: means[c]}, labels=ls_scan) - m0
            if j % 24 == 23 or j == len(comps) - 1:
                el = time.time() - t0
                print(f"scan {j + 1}/{len(comps)} {el / 60:.1f} min "
                      f"(~{el / (j + 1) * (len(comps) - j - 1) / 60:.0f} min left)", flush=True)
        pe = push_and_evidence(D, scan.pattern_answer)
        base_corr = m0 > 0
        oe0 = rs.order_effect(scan, base_corr)
        table = pd.DataFrame({
            "name": [c.name for c in comps], "layer": [c.layer for c in comps],
            "kind": [c.kind for c in comps], "head": [c.head for c in comps],
            "write_size": [sizes[c] for c in comps], "order_push": pe["order_push"],
            "evidence": pe["evidence"], "none": pe["none"],
            "accuracy_change": ((m0 + D) > 0).mean(1) - base_corr.mean(),
            "order_effect_change": [rs.order_effect(scan, (m0 + D[j]) > 0) - oe0
                                    for j in range(len(comps))]})
        ranked = rank_habit(table) if args.ranking == "push" else rank_pure(table)
        table["rank"] = table.name.map({n: i + 1 for i, n in enumerate(ranked)})
        table.to_csv(run.path("components.csv"), index=False)
        np.savez(run.path("scan.npz"), names=np.array(table.name, dtype=str),
                 prompt_ids=scan.prompt_id.to_numpy().astype(str), delta=D, margin_unablated=m0)
        ks = [k for k in ks if k <= len(ranked)]
        if not ks:
            raise SystemExit("no component weakens the habit")
        top = ranked[: max(ks)]
        # controls never contain a ranked component, nor (for the pure ranking) one of the
        # strongest habit carriers overall
        exclude = set(top) | set(rank_habit(table)[: max(ks)])

        ss = rs.Scorer(lm, sel, args.batch_size)
        ls_sel = sel.label_set.to_numpy()
        out = sel[KEEP].copy()
        out["margin_unablated"] = margins(lm, ss, labels=ls_sel)
        rng_m = np.random.default_rng(args.seed + 1)
        sets = {}
        for k in ks:
            sets[f"top{k}"] = top[:k]
            for j in range(args.n_matched):
                sets[f"matched{k}_{j}"] = draw_matched(top[:k], table, exclude, rng_m)
        for name, names in sets.items():
            out[f"margin_{name}"] = margins(lm, ss, {byname[n]: means[byname[n]] for n in names},
                                            labels=ls_sel)
            print(name, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        io.write_parquet(out, run.path("select_prompts.parquet"))
        base = condition_row(sel, out.margin_unablated)
        rows = []
        for k in ks:
            r = condition_row(sel, out[f"margin_top{k}"])
            mt = [condition_row(sel, out[f"margin_matched{k}_{j}"])
                  for j in range(args.n_matched)]
            avg = {key: float(np.mean([x[key] for x in mt])) for key in r}
            pe_t = push_and_evidence(out[f"margin_top{k}"] - out.margin_unablated,
                                     sel.pattern_answer)
            pe_m = [push_and_evidence(out[f"margin_matched{k}_{j}"] - out.margin_unablated,
                                      sel.pattern_answer) for j in range(args.n_matched)]
            rows.append({"k": k, **r, **{f"{key}_matched": v for key, v in avg.items()},
                         "reduction_beyond_matched": avg["order_effect"] - r["order_effect"],
                         "accuracy_beyond_matched": r["accuracy"] - avg["accuracy"],
                         "none_drop_beyond_matched": avg["accuracy_none"] - r["accuracy_none"],
                         "order_push": float(pe_t["order_push"]),
                         "evidence": float(pe_t["evidence"]),
                         "order_push_matched": float(np.mean([p["order_push"] for p in pe_m])),
                         "evidence_matched": float(np.mean([p["evidence"] for p in pe_m]))})
        st = pd.DataFrame(rows)
        st.to_csv(run.path("selection.csv"), index=False)
        k_sel, passed = choose_k(st, args.max_none_drop)
        rng_t = np.random.default_rng(args.seed + 2)
        controls = [draw_matched(top[:k_sel], table, exclude, rng_t)
                    for _ in range(args.n_test_matched)]
        summary = {
            "exploratory": True, "split": "val", "smoke": smoke, "n_components": len(comps),
            "ranking": args.ranking, "scan_from": args.scan_from,
            "n_habit_carriers": len(ranked), "selected_k": k_sel, "damage_check_passed": passed,
            "max_none_drop": args.max_none_drop, "selected_components": top[:k_sel],
            "test_controls": controls, "ranked": ranked, "sets": sets,
            "scan_unablated": {"accuracy": float(base_corr.mean()), "order_effect": oe0},
            "select_unablated": base, "n_scan": len(scan), "n_select": len(sel),
            "minutes": (time.time() - t0) / 60}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        show = table.sort_values("order_push").head(20).round(4)
        kinds = table.groupby("kind")[["order_push", "evidence"]].sum().round(3)
        check = "" if passed else " **No size passed the damage check.**"
        lines = [f"# Habit-carrier ablation: selection on val ({args.model})", "",
                 "**D-040, val (exploratory).** Scan: every component mean-ablated alone at the "
                 f"answer token on {len(scan)} prompts (half the category pairs); selection: the "
                 f"top k jointly on {len(sel)} prompts of the other half, against "
                 f"{args.n_matched} random sets matched in kind and write size per k."
                 + (" **SMOKE (subset of components).**" if smoke else ""), "",
                 f"Unablated (selection half): accuracy {base['accuracy']:.3f}, order effect "
                 f"{base['order_effect']:+.3f}. Habit carriers (order push < 0): {len(ranked)} "
                 f"of {len(comps)}.", "",
                 "Strongest 20 (order push and evidence: change in the correct-label margin, "
                 "logits):", "", show.to_markdown(index=False), "",
                 "Sum by kind:", "", kinds.to_markdown(), "",
                 "Joint ablation of the top k (selection half):", "",
                 st.round(4).to_markdown(index=False), "",
                 f"Selected k = **{k_sel}**{check}: {', '.join(top[:k_sel])}.", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


def test(args) -> None:
    src = io.REPO_ROOT / args.select_from
    io.require_val_source(args.select_from, args.model, "--select-from")
    if io.RunConfig.from_yaml(src / "config.yaml").extra.get("mode") != "select":
        raise SystemExit(f"{args.select_from} is not a select run")
    ssum = json.loads((src / "summary.json").read_text())
    if ssum.get("smoke"):
        raise SystemExit(f"{args.select_from} is a smoke run")
    chosen, controls = ssum["selected_components"], ssum["test_controls"]
    extra = {}
    if args.extra_sets:
        import yaml

        extra = yaml.safe_load((io.REPO_ROOT / args.extra_sets).read_text())["extra_sets"]
        bad = [k for k in extra if k in ("unablated", "ablated") or k.startswith("matched_")]
        if bad:
            raise SystemExit(f"--extra-sets: reserved names {bad}")
    if len(controls) < 2:
        raise SystemExit(f"{args.select_from} pre-drew {len(controls)} control sets; need 2+")
    df, phash = rs.load_prompts(args.prompt_set)
    if "val" in set(df.split):
        raise SystemExit("test mode does not run on val prompts")
    th = rs.load_theory(args.theory, args.model, df.split.iloc[0]) if args.theory else None
    if args.limit is None and io.git_state()["dirty"] is not False:
        raise SystemExit("a full test run needs a clean, committed tree (the test split is "
                         "looked at once); use --limit for a smoke test")
    df = rs.stratified(df, ["label_set", "pattern_answer"], args.limit, args.seed)
    cfg = io.RunConfig(exp="ablation", model=args.model, prompt_set=args.prompt_set,
                       desc="test", extra=vars(args) | {
                           "selected_components": chosen, "controls": controls,
                           "extra_sets": extra,
                           "n_prompts": len(df), "prompt_set_hash": phash,
                           "splits": sorted(set(df.split))})
    with io.Run(cfg) as run:
        lm = load_model(args.model)
        byname = {c.name: c for c in components(lm)}
        t0 = time.time()
        sc = rs.Scorer(lm, df, args.batch_size)
        ridx = rs.stratified(df.reset_index(), ["label_set", "pattern_answer"],
                             args.random_limit, args.seed)["index"].to_numpy()
        needed = sorted(set(chosen).union(*controls, *extra.values()))
        vals = capture_components(lm, [sc.seqs[i] for i in ridx], [sc.dec[i] for i in ridx],
                                  [byname[n] for n in needed], args.batch_size)
        labels = df.label_set.to_numpy()
        means = {n: label_set_means(vals[byname[n]], labels[ridx], np.ones(len(ridx), bool))
                 for n in needed}
        del vals

        def cond(names):
            return {byname[n]: means[n] for n in names}

        out = df[KEEP].copy()
        out["margin_unablated"] = margins(lm, sc, labels=labels)
        out["margin_ablated"] = margins(lm, sc, cond(chosen), labels=labels)
        print(f"ablated {(time.time() - t0) / 60:.1f} min", flush=True)
        mnames = []
        for j, names in enumerate(controls):
            m = np.full(len(df), np.nan)
            m[ridx] = margins(lm, sc, cond(names), idx=ridx, labels=labels)
            out[f"margin_matched_{j}"] = m
            mnames.append(f"matched_{j}")
            print(f"matched_{j} {(time.time() - t0) / 60:.1f} min", flush=True)
        for name, names in extra.items():
            m = np.full(len(df), np.nan)
            m[ridx] = margins(lm, sc, cond(names), idx=ridx, labels=labels)
            out[f"margin_{name}"] = m
            print(f"{name} {(time.time() - t0) / 60:.1f} min", flush=True)
        io.write_parquet(out, run.path("prompts.parquet"))

        conds = [c.removeprefix("margin_") for c in out if c.startswith("margin_")]
        crow, chg = [], []
        for c in conds:
            ok = out[f"margin_{c}"].notna().to_numpy()
            g = out[ok]
            pe = push_and_evidence(g[f"margin_{c}"] - g.margin_unablated, g.pattern_answer)
            crow.append({"condition": c, "n": int(ok.sum()),
                         **condition_row(g, g[f"margin_{c}"]),
                         "order_push": float(pe["order_push"]),
                         "evidence": float(pe["evidence"])})
            if c != "unablated":
                chg += rs.changes_from_unablated(g, c, args.n_boot, args.seed)
        crow, chg = pd.DataFrame(crow), pd.DataFrame(chg)
        crow.to_csv(run.path("conditions.csv"), index=False)
        chg.to_csv(run.path("changes.csv"), index=False)
        sub = out.iloc[ridx]
        beyond = rs.beyond_matched(sub, mnames, args.n_boot, args.seed)
        beyond.to_csv(run.path("beyond_matched.csv"), index=False)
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
        summary = {"exploratory": True, "split": sorted(set(df.split)), "select_from":
                   args.select_from, "selected_components": chosen, "controls": controls,
                   "extra_sets": extra,
                   "n_prompts": len(df), "n_control_prompts": len(ridx),
                   "reference": "label-set means over the control subset (every pattern)",
                   "conditions": crow.to_dict("records"), "changes": chg.to_dict("records"),
                   "beyond_matched": beyond.to_dict("records"),
                   "theory_link": None if link is None else link.to_dict("records"),
                   "minutes": (time.time() - t0) / 60}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        lines = [f"# Habit-carrier ablation on {', '.join(summary['split'])} ({args.model})",
                 "", f"**D-040 (exploratory).** {len(chosen)} components from "
                 f"`{args.select_from}` (val): {', '.join(chosen)}. {len(df)} m = 2 prompts; on "
                 f"{len(ridx)} of them, {len(controls)} random sets matched in kind and write "
                 "size. 95% CIs: category bootstrap.", "",
                 crow.round(3).to_markdown(index=False), "",
                 f"Ablation minus the mean of the matched sets (same {len(ridx)} prompts):", "",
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
    ap.add_argument("--n-scan", type=int, default=480, help="select: scan-half prompts")
    ap.add_argument("--n-select", type=int, default=2400, help="select: selection-half prompts")
    ap.add_argument("--ks", default="1,2,4,8,16,32", help="select: set sizes")
    ap.add_argument("--n-matched", type=int, default=3, help="select: matched sets per k")
    ap.add_argument("--n-test-matched", type=int, default=5,
                    help="select: control sets pre-drawn for the test")
    ap.add_argument("--max-none-drop", type=float, default=0.02,
                    help="select: damage check on prompts without a simple pattern")
    ap.add_argument("--ranking", default="push", choices=["push", "pure"],
                    help="select: habit carriers by order push (push), or only those whose "
                         "evidence score is >= 0 (pure; D-040 exploratory)")
    ap.add_argument("--scan-from", default=None,
                    help="select: reuse this val select run's scan (same prompts and seed)")
    ap.add_argument("--max-components", type=int, default=None,
                    help="select: scan only the first N components (smoke run)")
    ap.add_argument("--select-from", default=None, help="test: a val select run")
    ap.add_argument("--extra-sets", default=None,
                    help="test: YAML file whose `extra_sets` maps names to component lists "
                         "(exploratory sets, run on the control subset)")
    ap.add_argument("--theory", default=None, help="test: Exp 1 analysis run")
    ap.add_argument("--limit", type=int, default=None, help="test: stratified prompt sample")
    ap.add_argument("--random-limit", type=int, default=6000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "test" and not args.select_from:
        raise SystemExit("--mode test needs --select-from")
    (select if args.mode == "select" else test)(args)


if __name__ == "__main__":
    main()
