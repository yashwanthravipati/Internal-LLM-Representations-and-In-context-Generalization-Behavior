"""T-027: geometry of the query items under one demo context vs without demos (EXPLORATORY;
the design of Kirsanov et al. 2025: many items under one fixed context, against no prompt).

    uv run python scripts/run_context_geometry.py --run results/<fixed-context run> \
        --nodemo results/<no-demo run> [--state-step 2] [--capacity-draws 20]

Both runs must have cached `query_item` states: the fixed-context run on a prompt set with
`n_queries_per_class: -1` (Exp 1) or `n_queries_per_cell: -1` (Exp 2), the no-demo run on an
`experiment: nodemo` set of the same split. No model is run.

For every demo context and state, the query items' states are split into two classes (Exp 1:
the two categories; Exp 2: the cued attribute's values and, separately, the uncued one's), and
the same items' no-demo states likewise. Measures (analysis/incontext.py::two_class_geometry):
leave-one-out nearest-centroid accuracy, Sorscher's normalized centroid distance and dimension,
and the simulated capacity's critical dimension. Reported: in-context minus no-demo, averaged
over contexts, with a 95% bootstrap over clusters of contexts that share their query items (Exp
1: the category pair; Exp 2: the domain and cued attribute; 2026-12-02 review: contexts are not
independent); Exp 2 by condition (main vs random label),
so the mapping (main vs random label, our H2 contrast) and the examples themselves (context vs
no demos, Kirsanov's contrast) are separated.

Outputs: contexts.csv (one row per context x state x attribute), profile.csv, summary.json,
REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import context_geometry

from icl_geometry import io
from icl_geometry.analysis.causal import group_bootstrap
from icl_geometry.analysis.incontext import two_class_geometry
from icl_geometry.plotting import apply_style, depth, save

MEASURES = ["loo_accuracy", "signal", "dimension", "n_star"]


def load_run(path: str):
    src = io.REPO_ROOT / path
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    meta = json.loads((src / "metadata.json").read_text())
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    acts, index = io.load_activations(io.repo_path(meta["activation_cache"]), "query_item")
    rows = dict(zip(index.prompt_id, index.row, strict=True))
    return cfg, prompts.assign(row=prompts.prompt_id.map(rows)), acts


def boot_mean(v: np.ndarray, clusters: np.ndarray, n_boot: int,
              seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean of v, resampling clusters (contexts sharing query items)."""
    ok = np.isfinite(v)
    v, clusters = v[ok], np.asarray(clusters)[ok]
    if len(np.unique(clusters)) < 2:
        return float("nan"), float("nan")
    means = group_bootstrap({"v": v}, clusters, lambda m: m["v"], n_boot, seed)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="fixed-context run with query_item states")
    ap.add_argument("--nodemo", required=True, help="no-demo run with query_item states")
    ap.add_argument("--state-step", type=int, default=2)
    ap.add_argument("--capacity-draws", type=int, default=20, help="0 skips capacity")
    ap.add_argument("--min-per-class", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--desc", default="context-geometry")
    args = ap.parse_args()

    cfg, ctx, acts = load_run(args.run)
    _, nod, nacts = load_run(args.nodemo)
    exp = ctx.experiment.unique()
    if len(exp) != 1 or exp[0] not in ("exp1", "exp2"):
        raise SystemExit(f"need one experiment, got {exp}")
    exp = exp[0]
    bank = nod[nod.domain.isna()] if exp == "exp1" else nod[nod.domain.notna()]
    if exp == "exp1":
        nrow = dict(zip(bank.query_item, bank.row, strict=False))
    else:
        nrow = dict(zip(zip(bank.domain, bank.query_item, strict=True), bank.row, strict=False))
    ctx["key"] = ctx.demos.map(lambda ds: tuple((d["item"], d["label"]) for d in ds))
    ctx["cid"] = ctx.groupby(["condition", "key"], sort=False).ngroup()

    n_states = acts.shape[1]
    states = list(range(0, n_states, args.state_step))
    if n_states - 1 not in states:
        states.append(n_states - 1)

    out_cfg = io.RunConfig(exp="ctxgeom", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc=args.desc, extra=vars(args) | {"experiment": exp})
    with io.Run(out_cfg) as run:
        recs = []
        for cid, g in ctx.groupby("cid"):
            if exp == "exp1":
                splits = {"category": g.query_attrs.map(lambda q: q["category"])}
                nr = g.query_item.map(nrow)
            else:
                cued, uncued = g.cued_attr.iloc[0], g.uncued_attr.iloc[0]
                splits = {"cued": g.query_attrs.map(lambda q, a=cued: q[a]),
                          "uncued": g.query_attrs.map(lambda q, a=uncued: q[a])}
                nr = pd.Series(list(zip(g.domain, g.query_item, strict=True)),
                               index=g.index).map(nrow)
            if nr.isna().any():
                raise SystemExit(f"items missing from the no-demo run (context {cid})")
            for attr, lab in splits.items():
                vals = lab.unique()
                if len(vals) != 2:
                    continue
                y = (lab == vals[0]).to_numpy()
                if min(y.sum(), (~y).sum()) < args.min_per_class:
                    continue
                for s in states:
                    X_in = np.asarray(acts[g.row.to_numpy(), s], dtype=np.float32)
                    X_0 = np.asarray(nacts[nr.to_numpy().astype(int), s], dtype=np.float32)
                    a = two_class_geometry(X_in, y, args.capacity_draws, seed=cid)
                    b = two_class_geometry(X_0, y, args.capacity_draws, seed=cid)
                    cluster = ("|".join(sorted(g.category_pair.iloc[0])) if exp == "exp1"
                               else f"{g.domain.iloc[0]}|{g.cued_attr.iloc[0]}")
                    recs.append({"context": cid, "cluster": cluster,
                                 "condition": g.condition.iloc[0],
                                 "m": int(g.m.iloc[0]), "attribute": attr, "state": s,
                                 "depth": float(depth(s, n_states)), "n_items": len(g),
                                 **{f"{k}_context": a[k] for k in MEASURES},
                                 **{f"{k}_nodemo": b[k] for k in MEASURES}})
        per = pd.DataFrame(recs)
        for k in MEASURES:
            per[f"{k}_diff"] = per[f"{k}_context"] - per[f"{k}_nodemo"]
        per.to_csv(run.path("contexts.csv"), index=False)

        rows = []
        for (cond, attr, s), g in per.groupby(["condition", "attribute", "state"]):
            row = {"condition": cond, "attribute": attr, "state": s,
                   "depth": float(g.depth.iloc[0]), "n_contexts": len(g),
                   "n_clusters": int(g.cluster.nunique())}
            for k in MEASURES:
                for kind in ("context", "nodemo", "diff"):
                    row[f"{k}_{kind}"] = float(np.nanmean(g[f"{k}_{kind}"]))
                lo, hi = boot_mean(g[f"{k}_diff"].to_numpy(), g.cluster.to_numpy(),
                                   args.n_boot)
                row[f"{k}_diff_ci_low"], row[f"{k}_diff_ci_high"] = lo, hi
            rows.append(row)
        prof = pd.DataFrame(rows)
        prof.to_csv(run.path("profile.csv"), index=False)
        summary = {"exploratory": True, "experiment": exp, "n_contexts": int(per.context.nunique()),
                   "states": states, "n_states": int(n_states),
                   "items_per_context": float(per.n_items.median())}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(context_geometry({"ctxgeom": run.dir}), run.path("context_geometry.png"))
        cols = ["condition", "attribute", "state", "n_contexts", "loo_accuracy_context",
                "loo_accuracy_nodemo", "signal_diff", "signal_diff_ci_low", "signal_diff_ci_high",
                "n_star_diff"]
        lines = [f"# Query-item geometry in context vs without demos ({exp}, {cfg.model})", "",
                 "**EXPLORATORY (T-027).** Fixed-context run "
                 f"`{args.run}`, no-demo run `{args.nodemo}`; {summary['n_contexts']} contexts, "
                 f"median {summary['items_per_context']:.0f} query items each. diff = in "
                 "context minus no demo; 95% CI from a bootstrap over clusters of contexts "
                 "sharing query items (category pairs / domain x cue). n_star: "
                 "critical dimension of simulated capacity (lower = more separable).", "",
                 prof[cols].round(3).to_markdown(index=False), "",
                 "![geometry](context_geometry.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
