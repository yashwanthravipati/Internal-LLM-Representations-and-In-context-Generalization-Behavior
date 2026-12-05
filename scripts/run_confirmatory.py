"""The confirmatory family of D-023: six primary tests, Holm-Bonferroni at alpha = 0.05.

    uv run python scripts/run_confirmatory.py \
        --p1 results/<Exp 1 analysis run, select val / eval test> \
        --p2 results/<run_exp1_p2.py run on the Exp 1 test behavior> \
        --h2 results/<H2 run on the Exp 2 test run> \
        --p5 results/<H3 run, val -> test> \
        --p6 results/<the frozen P6 method's run on test>

Reads each run's saved statistics; nothing is recomputed. Every input is checked against the
choices frozen in `configs/confirmatory.yaml` (RUNBOOK §4b, "Freeze"), and that file is read from
the git commit the test-split runs recorded, not from the working tree, so it cannot change
after the test data exist. The checks (review B3 and the second review):

* every test-split run (behavior and analysis) is clean (`dirty: false`), and the frozen file
  is identical, with `frozen: true`, at every commit they recorded;
* P1: selected on the frozen val run and evaluated on test, at the frozen layer, with the frozen
  error measure, knowledge filter, geometry items and model, the category-relabelling null and
  enough permutations;
* P2: test behavior, the frozen m, enough permutations and bootstrap draws;
* P3/P4: test prompts, the D-021 windows, the twin null with every prompt paired and enough
  draws, the frozen delta, the val groups;
* P5: the frozen val run, cross-fitted features, enough bootstrap draws;
* P6: only the frozen method, representation and layer (method A: layers from the frozen val
  lens-geometry run), fitted or selected on val, enough bootstrap draws, converged fits;
* every reported estimate, interval and p-value is finite.

Any failed check stops the run; `--dry-run` reports anyway, marked NOT CONFIRMATORY (for
plumbing checks on val). `--frozen PATH` reads the frozen choices from a file instead of the
runs' commit, which is itself a failed check (dry runs only).

A test whose run is not given counts as p = 1, so the correction is always over six tests. H0
is rejected when the Holm-adjusted p <= alpha. P4's interval is the 90% jackknife CI (its
decision rule: inside +/- delta); the others are 95%.

Outputs CONFIRMATORY.md, family.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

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
FROZEN = "configs/confirmatory.yaml"


# ---------------------------------------------------------------------------
# Reading runs
# ---------------------------------------------------------------------------


def summary(path: str) -> dict:
    return json.loads((io.REPO_ROOT / path / "summary.json").read_text())


def config(path: str) -> io.RunConfig:
    return io.RunConfig.from_yaml(io.REPO_ROOT / path / "config.yaml")


def metadata(path: str) -> dict:
    f = io.REPO_ROOT / path / "metadata.json"
    return json.loads(f.read_text()) if f.exists() else {}


def same(a, b) -> bool:
    """Run paths compare equal however they were typed."""
    if a is None or b is None:
        return False
    return io.rel_path(io.REPO_ROOT / str(a).rstrip("/")) == \
        io.rel_path(io.REPO_ROOT / str(b).rstrip("/"))


def as_list(v) -> list:
    return [] if v is None else list(v) if isinstance(v, list | tuple) else [v]


_SPLITS: dict[str, set[str]] = {}


def run_splits(run: str) -> set[str]:
    """Splits of a behavior run's prompts."""
    key = io.rel_path(io.REPO_ROOT / run)
    if key not in _SPLITS:
        _SPLITS[key] = {r["split"] for r in io.read_jsonl(io.REPO_ROOT / config(run).prompt_set)}
    return _SPLITS[key]


def finite(*xs) -> bool:
    return all(x is not None and np.isfinite(float(x)) for x in xs)


FINITE_SHARE = 0.99  # share of the requested resamples that must be finite


def draws(test: str, what: str, requested, finite_n, minimum: int) -> list[str]:
    """Problems with a resample count. The frozen minimum applies to the draws *requested*
    (the run's config), and at least FINITE_SHARE of them must be finite: the scripts report
    finite draws only, and their defaults equal the minimums, so comparing that count alone
    would refuse a valid test over a single NaN draw (follow-up review)."""
    if requested is None or requested < minimum:
        return [f"{test}: {requested} {what} requested, fewer than {minimum}"]
    if finite_n is None or finite_n < FINITE_SHARE * requested:
        return [f"{test}: only {finite_n} of {requested} {what} finite"]
    return []


# ---------------------------------------------------------------------------
# The frozen choices
# ---------------------------------------------------------------------------


def frozen_spec(commits: list[str], path: str = FROZEN) -> tuple[dict | None, list[str]]:
    """The frozen file (`path`) as of the runs' commits: it must exist, be identical at every
    commit and say `frozen: true`."""
    problems, texts = [], {}
    for c in sorted(set(commits)):
        out = subprocess.run(["git", "show", f"{c}:{path}"], cwd=io.REPO_ROOT,
                             capture_output=True, text=True)
        if out.returncode:
            problems.append(f"{path} not found at commit {c[:10]}")
        else:
            texts[c] = out.stdout
    if not texts:
        return None, problems + ["no frozen choices to check against"]
    if len(set(texts.values())) > 1:
        problems.append(f"the runs' commits hold different versions of {path}")
    spec = yaml.safe_load(next(iter(texts.values())))
    if not spec.get("frozen"):
        problems.append(f"{path} is not frozen at the runs' commit")
    return spec, problems


def provenance(runs: list[str]) -> tuple[list[str], list[str]]:
    """(commits, problems) of the test-split runs: each must record a commit and be clean."""
    commits, problems = [], []
    for run in runs:
        git = metadata(run).get("git", {})
        if not git.get("commit"):
            problems.append(f"{run}: no git commit recorded")
        else:
            commits.append(git["commit"])
        if git.get("dirty") is not False:
            problems.append(f"{run}: not run from a clean tree (dirty: {git.get('dirty')})")
    return commits, problems


# ---------------------------------------------------------------------------
# Checks per test (spec None: only the checks that need no frozen choices)
# ---------------------------------------------------------------------------


def check_p1(path: str, spec: dict | None) -> list[str]:
    s, cfg = summary(path), config(path)
    ex, out = cfg.extra, []
    if s.get("exploratory", True) or ex.get("select_split") != "val" \
            or ex.get("eval_split") != "test":
        out.append("P1: not selected on val and evaluated on test")
    if s.get("null") != "category relabelling":
        out.append("P1: p is not from the category-relabelling null (review B2)")
    if spec is None:
        return out
    f = spec["p1"]
    if not any(same(b, spec["val_runs"]["exp1"]) for b in as_list(ex.get("behavior"))):
        out.append("P1: the layer was not selected on the frozen val run")
    if s.get("selected_layer") != f["layer"]:
        out.append(f"P1: layer {s.get('selected_layer')}, frozen {f['layer']}")
    for key, want in (("error", f["error"]), ("calib_error", f["calib_error"]),
                      ("geometry_items", f["geometry_items"]),
                      ("knowledge", spec["knowledge"])):
        if ex.get(key) != want:
            out.append(f"P1: {key} = {ex.get(key)!r}, frozen {want!r}")
    if cfg.model != spec["model"]:
        out.append(f"P1: model {cfg.model}, frozen {spec['model']}")
    out += draws("P1", "permutations", ex.get("n_perm"), s.get("n_perm"), f["min_perm"])
    return out


def check_p2(path: str, spec: dict | None) -> list[str]:
    s = summary(path)
    pe = s.get("pattern_effect", {})
    out = [] if s.get("split") == "test" else ["P2: not on test behavior"]
    if "ci95" not in pe:
        out.append("P2: no category-bootstrap CI (run scripts/run_exp1_p2.py)")
    if spec is None:
        return out
    f = spec["p2"]
    if pe.get("m") != f["m"]:
        out.append(f"P2: m = {pe.get('m')}, frozen {f['m']}")
    ex = config(path).extra
    out += draws("P2", "permutations", ex.get("n_perm"), pe.get("n_perm"), f["min_perm"])
    out += draws("P2", "bootstrap draws", ex.get("n_boot"), pe.get("n_boot"), f["min_boot"])
    if config(path).model != spec["model"]:
        out.append("P2: not the frozen model")
    return out


def check_h2(path: str, w: pd.DataFrame, spec: dict | None) -> list[str]:
    cfg = config(path)
    ex, out = cfg.extra, []
    src = ex.get("source_run")
    if src is None or run_splits(src) != {"test"}:
        out.append("P3/P4: the H2 run is not on test prompts")
    d = w[(w.position == "decision") & (w.claim == "h2_selectivity")]
    q = w[(w.position == "query_item") & (w.claim == "h2_delta_snr_cued")]
    if d.empty or q.empty:
        out.append("P3/P4: the H2 run lacks the decision or query-item window")
    if not d.empty:
        r = d.iloc[0]
        if r.get("null") != "twin":
            out.append("P3: not the twin null (review B1)")
        if r.get("n_unpaired", 1) != 0:
            out.append(f"P3: {r.get('n_unpaired')} prompts without a twin")
    if not q.empty and (not finite(q.iloc[0].tost_p) or ex.get("equivalence_delta") is None):
        out.append("P4: no equivalence test (run_exp2_h2.py --equivalence-delta)")
    if not ex.get("groups_from"):
        out.append("P3/P4: not restricted to the val groups (--groups-from, review B6)")
    if spec is None:
        return out
    f = spec["h2"]
    for pos, span in f["windows"].items():
        got = list(w[w.position == pos].layers.astype(str).unique())
        if got != [span]:
            out.append(f"P3/P4: {pos} window {got}, frozen {span}")
    if not d.empty:
        out += draws("P3", "permutations", ex.get("n_perm"), d.iloc[0].n_perm, f["min_perm"])
    if not d.empty and d.iloc[0].get("null") != f["perm_null"]:
        out.append(f"P3: null {d.iloc[0].get('null')}, frozen {f['perm_null']}")
    delta = ex.get("equivalence_delta")
    if f["delta"] is None or delta is None or not np.isclose(delta, f["delta"]):
        out.append(f"P4: delta {delta}, frozen {f['delta']}")
    if not same(ex.get("groups_from"), spec["val_runs"]["exp2"]):
        out.append("P3/P4: groups not from the frozen val run")
    if cfg.model != spec["model"]:
        out.append("P3/P4: not the frozen model")
    return out


def check_p5(path: str, spec: dict | None) -> list[str]:
    s, out = summary(path), []
    if not s.get("cross_fit", False):
        out.append("P5: val features not cross-fitted (review C5)")
    if config(path).extra.get("layer") is not None:
        out.append("P5: --layer override (the layer must be selected on val)")
    if not s.get("incremental_shift_baseline"):
        out.append("P5: no record of the baseline the gain is over (D-018 full baseline)")
    for key, split in (("val_run", "val"), ("test_run", "test")):
        run = s.get(key)
        if run is None or run_splits(run) != {split}:
            out.append(f"P5: {key} is not a {split} run")
    if spec is None:
        return out
    out += draws("P5", "bootstrap draws", config(path).extra.get("n_boot"),
                 s.get("incremental_shift", {}).get("n_boot"), spec["p5"]["min_boot"])
    if not same(s.get("val_run"), spec["val_runs"]["exp2"]):
        out.append("P5: not the frozen val run")
    if config(path).model != spec["model"]:
        out.append("P5: not the frozen model")
    return out


def p6_method(s: dict) -> str | None:
    if "loglik_gain_theory_over_order" in s:
        return "B"
    return "A" if "differences_to_full" in s else None


def check_p6(path: str, spec: dict | None, p1: str | None = None) -> list[str]:
    s, out = summary(path), []
    method = p6_method(s)
    if method is None:
        return ["P6: neither a sequence-theory (B) nor a lens-geometry (A) run"]
    if s.get("split") != "test":
        out.append("P6: not evaluated on test")
    if method == "B":
        if s.get("exploratory", True) or s.get("fit_split") != "val":
            out.append("P6: not fitted on val")
        conv = s.get("converged") or {}
        if not conv or not all(conv.values()):  # an empty record proves nothing
            out.append(f"P6: a probit fit did not converge (or none recorded): {conv}")
        # its SNR comes from a theory run; that must be the checked P1 run (follow-up review),
        # for the val fit as well as the test evaluation (2026-12-02 review)
        for key in ("theory_run", "fit_theory_run"):
            if not same(s.get(key), p1):
                out.append(f"P6: {key} {s.get(key)} is not the P1 run ({p1})")
    else:
        sel = s.get("select_from")
        if not sel or summary(sel).get("split") != "val":
            out.append("P6: layers not fixed on a val lens-geometry run (--select-from)")
    if spec is None:
        return out
    f = spec["p6"]
    if method != f["method"]:
        return out + [f"P6: a method {method} run, frozen method {f['method']}"]
    if method == "B":
        g = s["loglik_gain_theory_over_order"]
        if s.get("representation") != f["representation"] or s.get("layer") != f["layer"]:
            out.append(f"P6: {s.get('representation')} at layer {s.get('layer')}, frozen "
                       f"{f['representation']} at {f['layer']}")
        if not any(same(b, spec["val_runs"]["exp1"])
                   for b in as_list(config(path).extra.get("fit_behavior"))):
            out.append("P6: not fitted on the frozen val run")
    else:
        g = s["differences_to_full"].get(f["representation"])
        if g is None:
            return out + [f"P6: no representation {f['representation']!r} in the run"]
        if not same(s.get("select_from"), f["select_from"]) or g.get("layer") != f["layer"]:
            out.append("P6: layers not from the frozen val lens-geometry run")
    out += draws("P6", "bootstrap draws", config(path).extra.get("n_boot"), g.get("n_boot"),
                 f["min_boot"])
    return out


def test_behavior(run: str) -> set[str]:
    """The test-split behavior runs a run read (its `behavior` list)."""
    return {io.rel_path(io.REPO_ROOT / b) for b in as_list(config(run).extra.get("behavior"))
            if run_splits(b) == {"test"}}


def cross_checks(args) -> list[str]:
    """P2 and P6 must read the same test behavior as P1, and P5 the same test run as the H2
    source (2026-12-02 review): with a repeated test run either could pick another copy."""
    out = []
    if args.p1:
        ref = test_behavior(args.p1)
        for key in ("p2", "p6"):
            run = getattr(args, key)
            if run and test_behavior(run) != ref:
                out.append(f"{key.upper()}: test behavior {sorted(test_behavior(run))} is not "
                           f"P1's {sorted(ref)}")
    if args.h2 and args.p5:
        src, t = config(args.h2).extra.get("source_run"), summary(args.p5).get("test_run")
        if not same(src, t):
            out.append(f"P5: test run {t} is not the H2 source run {src}")
    return out


def test_runs(args) -> list[str]:
    """The test-split runs behind the inputs: the analyses and the behavior they read."""
    runs = [r for r in (args.p1, args.p2, args.h2, args.p5, args.p6) if r]
    behavior = []
    if args.p1:
        behavior += as_list(config(args.p1).extra.get("behavior"))
    if args.p2:
        behavior += as_list(config(args.p2).extra.get("behavior"))
    if args.h2:
        behavior += as_list(config(args.h2).extra.get("source_run"))
    if args.p5:
        behavior += as_list(summary(args.p5).get("test_run"))
    if args.p6:
        behavior += as_list(config(args.p6).extra.get("behavior"))
    behavior = [b for b in behavior if (io.REPO_ROOT / b / "config.yaml").exists()]
    return runs + [b for b in dict.fromkeys(behavior) if run_splits(b) == {"test"}]


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("p1", "p2", "h2", "p5", "p6"):
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true",
                    help="report even if the inputs fail the checks (NOT CONFIRMATORY)")
    ap.add_argument("--frozen", default=None,
                    help="read the frozen choices from this file (dry runs only)")
    args = ap.parse_args()

    runs = test_runs(args)
    commits, problems = provenance(runs)
    if args.frozen:
        spec = yaml.safe_load(Path(args.frozen).read_text())
        problems.append(f"frozen choices read from {args.frozen}, not from the runs' commit")
    else:
        spec, p = frozen_spec(commits)
        problems += p

    rows, missing = [], []

    def add(test, est, lo, hi, p, source, level=0.95):
        if not finite(est, lo, hi, p):
            problems.append(f"{test}: a non-finite estimate, interval or p-value")
        rows.append({"test": test, "claim": CLAIMS[test], "estimate": est, "ci_low": lo,
                     "ci_high": hi, "ci_level": level, "p": p, "source": source})

    if args.p1:
        problems += check_p1(args.p1, spec)
        s = summary(args.p1)
        add("P1", s["rho"], s["ci95"][0], s["ci95"][1], s["perm_p"], args.p1)
    if args.p2:
        problems += check_p2(args.p2, spec)
        pe = summary(args.p2)["pattern_effect"]
        lo, hi = pe.get("ci95", [np.nan, np.nan])
        add("P2", pe["difference"], lo, hi, pe["p_one_sided"], args.p2)
    if args.h2:
        w = pd.read_csv(io.REPO_ROOT / args.h2 / "h2_windows.csv")
        problems += check_h2(args.h2, w, spec)
        d = w[(w.position == "decision") & (w.claim == "h2_selectivity")]
        q = w[(w.position == "query_item") & (w.claim == "h2_delta_snr_cued")]
        if len(d):
            d = d.iloc[0]
            add("P3", d.estimate, d.jack_ci_low, d.jack_ci_high, d.perm_p, args.h2)
        if len(q):
            q = q.iloc[0]
            add("P4", q.estimate, q.get("jack90_ci_low", np.nan),
                q.get("jack90_ci_high", np.nan), q.tost_p, args.h2, level=0.90)
    if args.p5:
        problems += check_p5(args.p5, spec)
        inc = summary(args.p5)["incremental_shift"]
        add("P5", inc["gain"], inc["ci_low"], inc["ci_high"], inc["p_le_0"], args.p5)
    if args.p6:
        p6_problems = check_p6(args.p6, spec, args.p1)
        problems += p6_problems
        s = summary(args.p6)
        method = p6_method(s)
        if method == "B":
            g = s["loglik_gain_theory_over_order"]
            add("P6", g["gain"], g["ci95"][0], g["ci95"][1], g["p_le_0"], args.p6)
        elif method == "A":
            rep = (spec or {}).get("p6", {}).get("representation")
            d = s["differences_to_full"].get(rep)
            if d is not None:
                add("P6", d["rho"] - d["rho_full"], d["difference_ci95"][0],
                    d["difference_ci95"][1], d["p_le_0"], args.p6)
    problems += cross_checks(args)
    present = {r["test"] for r in rows}
    for test in CLAIMS:  # a missing test counts as p = 1: the family is always six tests
        if test not in present:
            missing.append(test)
            rows.append({"test": test, "claim": CLAIMS[test], "estimate": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "ci_level": 0.95, "p": 1.0,
                         "source": "MISSING"})
    problems = list(dict.fromkeys(problems))
    if problems and not args.dry_run:
        raise SystemExit("not the frozen confirmatory inputs:\n  " + "\n  ".join(problems))

    order = {t: i for i, t in enumerate(CLAIMS)}
    rows.sort(key=lambda r: order[r["test"]])
    table = family_table(rows, args.alpha)
    cfg = io.RunConfig(exp="confirmatory", model="-", prompt_set="-",
                       desc="d023-dryrun" if problems else "d023",
                       extra=vars(args) | {"missing": missing, "problems": problems,
                                           "test_runs": runs, "frozen": spec})
    with io.Run(cfg) as run:
        table.to_csv(run.path("family.csv"), index=False)
        run.path("summary.json").write_text(json.dumps(
            {"alpha": args.alpha, "confirmatory": not problems, "problems": problems,
             "missing": missing, "frozen": spec, "test_runs": runs,
             "family": table.to_dict("records")}, indent=2, default=float))
        lines = ["# Confirmatory family (D-023)", ""]
        if problems:
            lines += ["**DRY RUN, NOT CONFIRMATORY.** The inputs fail these checks:", "",
                      *[f"- {p}" for p in problems], ""]
        lines += [f"Holm-Bonferroni over all six tests (a missing test counts as p = 1), "
                  f"familywise alpha = {args.alpha}; H0 rejected when the adjusted p <= alpha. "
                  "One-sided p-values; P4 is the equivalence test (larger of the two one-sided "
                  "p-values) and its interval is the 90% jackknife CI that must lie inside "
                  "+/- delta. Other CIs are 95%: jackknife for P3 (T-036), category or item "
                  f"bootstrap otherwise. Frozen choices: `{FROZEN}` at the runs' commit.", ""]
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
