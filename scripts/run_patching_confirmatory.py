"""D-030: the pre-registered patching family on the test split.

    uv run python scripts/run_patching_confirmatory.py \
        --exp1 results/<exp1-order patching run on exp1_orderpairs_test> \
        --exp2 results/<exp2 patching run on exp2_fixedctx_test>

No model is run. The choices are frozen in `configs/patching_confirmatory.yaml`, read from the
git commit the two test runs recorded (as run_confirmatory.py does for D-023). Four tests,
Holm-Bonferroni over the four at the frozen alpha; 95% CIs, 90% for the equivalence tests;
bootstrap with the frozen number of draws over the frozen unit of each experiment (Exp 1: query
items; Exp 2: demo contexts, since targets with the same demos share the patching effect at
the answer position):

* C1, Exp 1 answer position: patching the frozen state from the same demos in a
  non-alternating order restores more than `threshold` of the accuracy gap (recovery).
* C2, Exp 1 query word: patching the frozen window of states at once restores less than
  +/- margin of it (equivalence: two one-sided tests).
* C3, Exp 2 answer position: a patch from the other cue lowers accuracy more than a patch from
  the shuffled-label twin (paired by target: other cue - shuffled < 0).
* C4, Exp 2 query word: other cue - shuffled lies within +/- margin (equivalence).

Refused (reported as problems; the result is then NOT CONFIRMATORY): runs from a dirty tree,
a frozen file that differs between the runs' commits or is not frozen, another model or model
revision, another prompt set or hash, a non-test split, a --limit, missing frozen conditions or
other windows, and a non-finite estimate, interval or p, or under 99% finite bootstrap draws
(recovery is undefined when the resampled source and target accuracies tie).
`--frozen PATH` reads the choices from a file instead (dry runs and plumbing checks only; it is
itself a problem).

Outputs: CONFIRMATORY.md, family.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from run_confirmatory import config, frozen_spec, metadata, provenance, same

from icl_geometry import io
from icl_geometry.analysis.causal import (
    bootstrap_p,
    demo_contexts,
    equivalence,
    paired_contrast,
    recovery,
    recovery_draws,
)
from icl_geometry.analysis.confirmatory import family_table

FROZEN = "configs/patching_confirmatory.yaml"
MIN_FINITE = 0.99  # share of finite bootstrap draws


def load(run: str, part: dict) -> tuple[pd.DataFrame, list[str]]:
    """patched.parquet with a `demo_context` column from the frozen prompt set (checked
    against its frozen hash)."""
    res = pd.read_parquet(io.REPO_ROOT / run / "patched.parquet")
    records = io.read_jsonl(io.REPO_ROOT / part["prompt_set"])
    problems = []
    if io.prompt_set_hash(records) != part["prompt_set_hash"]:
        problems.append(f"{part['prompt_set']} on disk does not match its frozen hash")
    ctx = res.target_id.map(demo_contexts(pd.DataFrame(records)))
    if ctx.isna().any():
        problems.append(f"{run}: targets missing from {part['prompt_set']}")
    return res.assign(demo_context=ctx.fillna("?")), problems


def check_run(run: str, design: str, part: dict, spec: dict) -> list[str]:
    out = []
    cfg = config(run)
    ex = cfg.extra
    if ex.get("design") != design:
        out.append(f"{run}: design {ex.get('design')}, expected {design}")
    if cfg.model != spec["model"]:
        out.append(f"{run}: model {cfg.model}, frozen {spec['model']}")
    if not same(cfg.prompt_set, part["prompt_set"]):
        out.append(f"{run}: prompt set {cfg.prompt_set}, frozen {part['prompt_set']}")
    if ex.get("prompt_set_hash") != part["prompt_set_hash"]:
        out.append(f"{run}: prompt set hash {ex.get('prompt_set_hash')}, frozen "
                   f"{part['prompt_set_hash']}")
    if ex.get("splits") != ["test"]:
        out.append(f"{run}: splits {ex.get('splits')}, not the test split alone")
    if ex.get("limit"):
        out.append(f"{run}: --limit {ex['limit']} (the frozen test uses every target)")
    if metadata(run).get("status") != "ok":
        out.append(f"{run}: status {metadata(run).get('status')}")
    rev = metadata(run).get("model_revisions", {}).get(spec["model"])
    if spec.get("model_revision") and rev != spec["model_revision"]:
        out.append(f"{run}: model revision {rev}, frozen {spec['model_revision']}")
    if design == "exp1-order" and ex.get("exp1_windows") != part["windows"]:
        out.append(f"{run}: --exp1-windows {ex.get('exp1_windows')!r}, frozen "
                   f"{part['windows']!r}")
    if design == "exp2":
        for k in ("query_window", "decision_window"):
            if str(ex.get(k)) != str(part[k]):
                out.append(f"{run}: {k} {ex.get(k)}, frozen {part[k]}")
    return out


def pct(d: np.ndarray, q: float) -> float:
    """Percentile of the finite draws (NaN when there are none; refused as non-finite)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, q)) if len(d) else float("nan")


def tests(r1: pd.DataFrame, r2: pd.DataFrame, spec: dict) -> tuple[list[dict], list[str]]:
    nb, rows, problems = int(spec["min_boot"]), [], []
    e1, e2 = spec["exp1"], spec["exp2"]
    u1, u2 = e1.get("bootstrap_unit", "query_item"), e2.get("bootstrap_unit", "query_item")

    def finite_share(test, d):
        share = float(np.isfinite(d).mean())
        if share < MIN_FINITE:
            problems.append(f"{test}: only {share:.1%} of the bootstrap draws are finite")
        return share

    def cond(res, name, test):
        g = res[res.condition == name]
        if g.empty:
            problems.append(f"{test}: condition {name!r} is missing from the run")
        return g

    g = cond(r1, e1["C1"]["condition"], "C1")
    if len(g):
        est = recovery(g.correct.mean(), g.baseline_correct.mean(), g.source_correct.mean())
        d = recovery_draws(g, nb, group=u1)
        rows.append({"test": "C1", "unit": u1, "finite_draws": finite_share("C1", d),
                     "claim": f"Exp 1: patching {e1['C1']['condition']} restores "
                     f"more than {e1['C1']['threshold']} of the accuracy gap",
                     "estimate": est, "ci_low": pct(d, 2.5), "ci_high": pct(d, 97.5),
                     "ci_level": 0.95,
                     "p": bootstrap_p(d, e1["C1"]["threshold"], greater=True),
                     "n": len(g), "n_items": int(g.query_item.nunique())})
    g = cond(r1, e1["C2"]["condition"], "C2")
    if len(g):
        est = recovery(g.correct.mean(), g.baseline_correct.mean(), g.source_correct.mean())
        d = recovery_draws(g, nb, group=u1)
        eq = equivalence(d, e1["C2"]["margin"])
        rows.append({"test": "C2", "unit": u1, "finite_draws": finite_share("C2", d),
                     "claim": f"Exp 1: patching {e1['C2']['condition']} restores "
                     f"less than +/- {e1['C2']['margin']} of the gap (equivalence)",
                     "estimate": est, "ci_low": eq["ci90"][0], "ci_high": eq["ci90"][1],
                     "ci_level": 0.90, "p": eq["p"], "margin": e1["C2"]["margin"],
                     "n": len(g), "n_items": int(g.query_item.nunique())})
    for test in ("C3", "C4"):
        c = e2[test]
        a, b = cond(r2, c["a"], test), cond(r2, c["b"], test)
        if not (len(a) and len(b)):
            continue
        unit = "demo_context" if u2 == "demo_context" else "query_item"
        est, d, n = paired_contrast(a, b, nb, group=unit)
        row = {"test": test, "unit": unit, "finite_draws": finite_share(test, d), "estimate": est,
               "n": n, "n_items": int(a.query_item.nunique()),
               "n_contexts": int(a.demo_context.nunique())}
        if "margin" in c:
            eq = equivalence(d, c["margin"])
            row |= {"claim": f"Exp 2: accuracy({c['a']}) - accuracy({c['b']}) within +/- "
                    f"{c['margin']} (equivalence)", "ci_low": eq["ci90"][0],
                    "ci_high": eq["ci90"][1], "ci_level": 0.90, "p": eq["p"],
                    "margin": c["margin"]}
        else:
            row |= {"claim": f"Exp 2: accuracy({c['a']}) - accuracy({c['b']}) < 0",
                    "ci_low": float(np.percentile(d, 2.5)),
                    "ci_high": float(np.percentile(d, 97.5)), "ci_level": 0.95,
                    "p": bootstrap_p(d, 0.0, greater=False)}
        rows.append(row)
    for r in rows:
        bad = [k for k in ("estimate", "ci_low", "ci_high", "p") if not np.isfinite(r[k])]
        if bad:
            problems.append(f"{r['test']}: non-finite {', '.join(bad)}")
    return rows, problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True, help="exp1-order patching run on the test set")
    ap.add_argument("--exp2", required=True, help="exp2 patching run on the test set")
    ap.add_argument("--frozen", default=None,
                    help="read the frozen choices from this file (dry runs only)")
    args = ap.parse_args()

    commits, problems = provenance([args.exp1, args.exp2])
    if args.frozen:
        spec = yaml.safe_load(Path(args.frozen).read_text())
        problems.append(f"frozen choices read from {args.frozen}, not from the runs' commit")
        if not spec.get("frozen"):
            problems.append(f"{args.frozen} is not frozen")
    else:
        spec, p = frozen_spec(commits, FROZEN)
        problems += p
    if spec is None:
        raise SystemExit("no frozen choices: " + "; ".join(problems))
    problems += check_run(args.exp1, "exp1-order", spec["exp1"], spec)
    problems += check_run(args.exp2, "exp2", spec["exp2"], spec)
    (r1, p1), (r2, p2) = load(args.exp1, spec["exp1"]), load(args.exp2, spec["exp2"])
    rows, p = tests(r1, r2, spec)
    problems += p1 + p2 + p
    for t in ("C1", "C2", "C3", "C4"):  # a missing test counts as p = 1
        if t not in {r["test"] for r in rows}:
            rows.append({"test": t, "claim": "missing", "estimate": np.nan, "ci_low": np.nan,
                         "ci_high": np.nan, "ci_level": np.nan, "p": np.nan})
    fam = family_table(sorted(rows, key=lambda r: r["test"]), float(spec["alpha"]))
    confirmatory = not problems

    cfg = io.RunConfig(exp="patchingconfirmatory", model=spec["model"], prompt_set="-",
                       desc="d030", extra=vars(args))
    with io.Run(cfg) as run:
        fam.to_csv(run.path("family.csv"), index=False)
        summary = {"confirmatory": confirmatory, "problems": problems, "frozen": spec,
                   "test_runs": [args.exp1, args.exp2], "family": fam.to_dict("records")}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        head = ("**Confirmatory (D-030):** every check passed." if confirmatory else
                "**NOT CONFIRMATORY.** Problems:\n\n" + "\n".join(f"- {p}" for p in problems))
        show = fam[["test", "claim", "estimate", "ci_low", "ci_high", "ci_level", "p",
                    "p_holm", "reject_h0"]]
        lines = ["# Patching family on the test split (D-030)", "", head, "",
                 f"Runs: `{args.exp1}`, `{args.exp2}`. Holm-Bonferroni over four tests at alpha "
                 f"= {spec['alpha']}; bootstrap ({spec['min_boot']} draws) over "
                 f"{spec['exp1'].get('bootstrap_unit', 'query_item')} (Exp 1) and "
                 f"{spec['exp2'].get('bootstrap_unit', 'query_item')} (Exp 2). A test is "
                 "decided by its Holm-adjusted p, so for C2/C4 an interval inside the margin "
                 "can still leave H0 standing after Holm.", "",
                 show.round(4).to_markdown(index=False), ""]
        run.path("CONFIRMATORY.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
