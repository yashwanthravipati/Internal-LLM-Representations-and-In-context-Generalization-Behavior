"""The confirmatory family of D-023: six primary tests, Holm-Bonferroni at alpha = 0.05.

    uv run python scripts/run_confirmatory.py \
        --p1 results/<Exp 1 analysis run, select val / eval test> \
        --p2 results/<run_exp1_p2.py run on the Exp 1 test behavior> \
        --h2 results/<H2 run on the Exp 2 test run: --equivalence-delta, --groups-from <val>> \
        --p5 results/<H3 run, val -> test> \
        --p6 results/<sequence-theory run fit on val / eval test, or lens-geometry run with
                     --select-from> [--p6-representation jspace]

Reads each run's saved statistics; nothing is recomputed. Before anything is reported, each
input is checked to be the frozen test-split analysis (review B3): P1 selected on val and
evaluated on test with the category-relabelling null; P2 on test behavior; P3/P4 on test prompts
at the D-021 windows, with the twin null (>= 2000 draws at the decision window), an equivalence
margin and the val groups; P5 fit on val and scored on test; P6 fit or selected on val and
evaluated on test. Any failed check stops the run; `--dry-run` reports anyway, marked NOT
CONFIRMATORY (for plumbing checks on val).

A test whose run is not given counts as p = 1 in the family, so the correction is always over
six tests. H0 is rejected when the Holm-adjusted p <= alpha. P4's interval is the 90% jackknife
CI (its decision rule: inside +/- delta); the others are 95%.

Outputs CONFIRMATORY.md, family.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis.confirmatory import family_table

CLAIMS = {
    "P1": "H1: Eq. 1 error predicts LLM soft error (rho within m) > 0",
    "P2": "Demo order: accuracy continues - breaks at m = 2 > 0",
    "P3": "H2b: decision window, ΔSNR_cued - ΔSNR_uncued > 0",
    "P4": "H2a null: query window, ΔSNR_cued within ±δ (equivalence)",
    "P5": "H3: shift score's AUROC gain over the full baseline > 0",
    "P6": "New predictor beats its baseline",
}
D021_WINDOWS = {"query_item": "5-14", "decision": "15-19"}
MIN_PERM = 2000
MIN_BOOT = 2000


def summary(path: str) -> dict:
    return json.loads((io.REPO_ROOT / path / "summary.json").read_text())


def config(path: str) -> io.RunConfig:
    return io.RunConfig.from_yaml(io.REPO_ROOT / path / "config.yaml")


def prompt_splits(prompt_set: str) -> set[str]:
    return {r["split"] for r in io.read_jsonl(io.REPO_ROOT / prompt_set)}


def check_p1(path: str) -> list[str]:
    s, ex = summary(path), config(path).extra
    out = []
    if s.get("exploratory", True) or ex.get("select_split") != "val" \
            or ex.get("eval_split") != "test":
        out.append("P1: not selected on val and evaluated on test")
    if s.get("null") != "category relabelling":
        out.append("P1: p is not from the category-relabelling null (review B2)")
    return out


def check_p2(path: str) -> list[str]:
    s = summary(path)
    out = [] if s.get("split") == "test" else ["P2: not on test behavior"]
    if "ci95" not in s.get("pattern_effect", {}):
        out.append("P2: no category-bootstrap CI (run scripts/run_exp1_p2.py)")
    return out


def check_h2(path: str, w: pd.DataFrame) -> list[str]:
    cfg = config(path)
    ex, out = cfg.extra, []
    src = config(ex["source_run"]) if "source_run" in ex else None
    if src is None or prompt_splits(src.prompt_set) != {"test"}:
        out.append("P3/P4: the H2 run is not on test prompts")
    for pos, span in D021_WINDOWS.items():
        got = w[w.position == pos].layers.astype(str).unique()
        if list(got) != [span]:
            out.append(f"P3/P4: {pos} window is {list(got)}, not the D-021 window {span}")
    d = w[(w.position == "decision") & (w.claim == "h2_selectivity")]
    if d.empty or d.iloc[0].get("null") != "twin" or d.iloc[0].n_perm < MIN_PERM:
        out.append(f"P3: needs the twin null with >= {MIN_PERM} draws (review B1)")
    q = w[(w.position == "query_item") & (w.claim == "h2_delta_snr_cued")]
    if q.empty or not np.isfinite(q.iloc[0].tost_p) or ex.get("equivalence_delta") is None:
        out.append("P4: no equivalence test (run_exp2_h2.py --equivalence-delta)")
    if not ex.get("groups_from"):
        out.append("P3/P4: not restricted to the val groups (--groups-from, review B6)")
    return out


def check_p5(path: str) -> list[str]:
    s, out = summary(path), []
    if not s.get("cross_fit", False):
        out.append("P5: val features not cross-fitted (review C5)")
    inc = s.get("incremental_shift", {})
    if inc.get("n_boot", 0) < MIN_BOOT:
        out.append(f"P5: fewer than {MIN_BOOT} bootstrap draws")
    for key, split in (("val_run", "val"), ("test_run", "test")):
        run = s.get(key)
        if run is None or prompt_splits(config(run).prompt_set) != {split}:
            out.append(f"P5: {key} is not a {split} run")
    return out


def check_p6(path: str, representation: str | None) -> list[str]:
    s, out = summary(path), []
    if "loglik_gain_theory_over_order" in s:  # method B (or A + B)
        if s.get("exploratory", True) or s.get("fit_split") != "val" or s.get("split") != "test":
            out.append("P6: not fitted on val and evaluated on test")
        if s["loglik_gain_theory_over_order"].get("n_boot", 0) < MIN_BOOT:
            out.append(f"P6: fewer than {MIN_BOOT} bootstrap draws")
        if not all(s.get("converged", {}).values()):
            out.append(f"P6: a probit fit did not converge: {s.get('converged')}")
    elif "differences_to_full" in s:  # method A
        if not s.get("select_from") or s.get("split") != "test":
            out.append("P6: layers not fixed on val (--select-from) or not on test")
        if representation not in s["differences_to_full"]:
            out.append(f"P6: no representation {representation!r} in the run")
        elif s["differences_to_full"][representation].get("n_boot", 0) < MIN_BOOT:
            out.append(f"P6: fewer than {MIN_BOOT} bootstrap draws")
    else:
        out.append("P6: neither a sequence-theory (P6-B) nor a lens-geometry (P6-A) run")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("p1", "p2", "h2", "p5", "p6"):
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--p6-representation", default=None, help="for a lens-geometry P6 run")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true",
                    help="report even if the inputs fail the checks (NOT CONFIRMATORY)")
    args = ap.parse_args()

    rows, missing, problems = [], [], []

    def add(test, est, lo, hi, p, source, level=0.95):
        rows.append({"test": test, "claim": CLAIMS[test], "estimate": est, "ci_low": lo,
                     "ci_high": hi, "ci_level": level, "p": p, "source": source})

    if args.p1:
        problems += check_p1(args.p1)
        s = summary(args.p1)
        add("P1", s["rho"], s["ci95"][0], s["ci95"][1], s["perm_p"], args.p1)
    if args.p2:
        problems += check_p2(args.p2)
        pe = summary(args.p2)["pattern_effect"]
        lo, hi = pe.get("ci95", [np.nan, np.nan])
        add("P2", pe["difference"], lo, hi, pe["p_one_sided"], args.p2)
    if args.h2:
        w = pd.read_csv(io.REPO_ROOT / args.h2 / "h2_windows.csv")
        problems += check_h2(args.h2, w)
        d = w[(w.position == "decision") & (w.claim == "h2_selectivity")].iloc[0]
        add("P3", d.estimate, d.jack_ci_low, d.jack_ci_high, d.perm_p, args.h2)
        q = w[(w.position == "query_item") & (w.claim == "h2_delta_snr_cued")].iloc[0]
        add("P4", q.estimate, q.get("jack90_ci_low", np.nan), q.get("jack90_ci_high", np.nan),
            q.tost_p, args.h2, level=0.90)
    if args.p5:
        problems += check_p5(args.p5)
        inc = summary(args.p5)["incremental_shift"]
        add("P5", inc["gain"], inc["ci_low"], inc["ci_high"], inc["p_le_0"], args.p5)
    if args.p6:
        problems += check_p6(args.p6, args.p6_representation)
        s = summary(args.p6)
        if "loglik_gain_theory_over_order" in s:
            g = s["loglik_gain_theory_over_order"]
            add("P6", g["gain"], g["ci95"][0], g["ci95"][1], g["p_le_0"], args.p6)
        elif args.p6_representation in s.get("differences_to_full", {}):
            d = s["differences_to_full"][args.p6_representation]
            add("P6", d["rho"] - d["rho_full"], d["difference_ci95"][0],
                d["difference_ci95"][1], d["p_le_0"], args.p6)
    present = {r["test"] for r in rows}
    for test in CLAIMS:  # a missing test counts as p = 1: the family is always six tests
        if test not in present:
            missing.append(test)
            add(test, np.nan, np.nan, np.nan, 1.0, "MISSING")
    if problems and not args.dry_run:
        raise SystemExit("not the frozen confirmatory inputs:\n  " + "\n  ".join(problems))

    order = {t: i for i, t in enumerate(CLAIMS)}
    rows.sort(key=lambda r: order[r["test"]])
    table = family_table(rows, args.alpha)
    cfg = io.RunConfig(exp="confirmatory", model="-", prompt_set="-",
                       desc="d023-dryrun" if args.dry_run else "d023",
                       extra=vars(args) | {"missing": missing, "problems": problems})
    with io.Run(cfg) as run:
        table.to_csv(run.path("family.csv"), index=False)
        run.path("summary.json").write_text(json.dumps(
            {"alpha": args.alpha, "confirmatory": not problems, "problems": problems,
             "missing": missing, "family": table.to_dict("records")}, indent=2, default=float))
        lines = ["# Confirmatory family (D-023)", ""]
        if problems:
            lines += ["**DRY RUN, NOT CONFIRMATORY.** The inputs fail these checks:", "",
                      *[f"- {p}" for p in problems], ""]
        lines += [f"Holm-Bonferroni over all six tests (a missing test counts as p = 1), "
                  f"familywise alpha = {args.alpha}; H0 rejected when the adjusted p <= alpha. "
                  "One-sided p-values; P4 is the equivalence test (larger of the two one-sided "
                  "p-values) and its interval is the 90% jackknife CI that must lie inside "
                  "+/- delta. Other CIs are 95%: jackknife for P3 (T-036), category or item "
                  "bootstrap otherwise.", ""]
        if missing:
            lines += [f"**Missing from the family (p = 1):** {', '.join(missing)}.", ""]
        lines += [table.drop(columns="source").round(4).to_markdown(index=False), "",
                  "Sources: " + "; ".join(f"{r.test} `{r.source}`" for r in table.itertuples()),
                  ""]
        run.path("CONFIRMATORY.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
