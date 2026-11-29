"""Check that two behavior runs agree on the prompts they share (preflight, D-026).

    uv run python scripts/compare_behavior.py results/<run A> results/<run B> [--tol 0.01]

Joins the two runs' behavior on prompt_id and reports, for every score both runs have (margin,
cf_margin, label_mass, cf_label_mass), the largest and mean absolute difference, and how often
the answers (correct or not) agree. Exits with status 1 (review D) if

* the runs share no prompt, or the shared prompts do not cover the smaller run (unless
  --allow-partial),
* one run has a score column the other lacks (e.g. one was run without calibration),
* any compared value is non-finite (NaN or +-inf) in either run, or
* any largest difference exceeds --tol (default 0.01 for the log-odds margins; label masses
  are probabilities and use --tol / 10).

So a rerun on the same model, dtype and GPU type can be checked against an earlier run.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from icl_geometry import io

COLUMNS = ("margin", "cf_margin", "label_mass", "cf_label_mass")


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    j = a.merge(b, on="prompt_id", suffixes=("_a", "_b"))
    out = {"n_a": len(a), "n_b": len(b), "shared_prompts": len(j),
           "covers_smaller_run": len(j) == min(len(a), len(b)) and len(j) > 0,
           "answer_agreement": float((j.correct_a == j.correct_b).mean()) if len(j) else np.nan,
           "columns": {}}
    out["unmatched_columns"] = sorted(c for c in COLUMNS if (c in a) != (c in b))
    for c in COLUMNS:
        if f"{c}_a" not in j or f"{c}_b" not in j:
            continue
        va, vb = j[f"{c}_a"].to_numpy(float), j[f"{c}_b"].to_numpy(float)
        with np.errstate(invalid="ignore"):  # inf - inf; counted as non-finite below
            d = np.abs(va - vb)
        out["columns"][c] = {"n_nonfinite": int((~np.isfinite(va)).sum()
                                                + (~np.isfinite(vb)).sum()),
                             "max_abs_diff": float(np.max(d)) if len(d) else np.nan,
                             "mean_abs_diff": float(np.mean(d)) if len(d) else np.nan}
    return out


def failures(out: dict, tol: float, allow_partial: bool = False) -> list[str]:
    bad = []
    if not out["shared_prompts"]:
        bad.append("no shared prompts")
    elif not out["covers_smaller_run"] and not allow_partial:
        bad.append(f"only {out['shared_prompts']} shared prompts of {min(out['n_a'], out['n_b'])}")
    if "margin" not in out["columns"]:
        bad.append("no margin column")
    if out["unmatched_columns"]:
        bad.append(f"only one run has {out['unmatched_columns']}")
    for c, r in out["columns"].items():
        limit = tol / 10 if "mass" in c else tol
        if r["n_nonfinite"]:
            bad.append(f"{c}: {r['n_nonfinite']} non-finite values")
        elif not r["max_abs_diff"] <= limit:
            bad.append(f"{c}: max difference {r['max_abs_diff']:.3g} > {limit:.3g}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--tol", type=float, default=0.01, help="largest allowed margin difference")
    ap.add_argument("--allow-partial", action="store_true",
                    help="do not require the shared prompts to cover the smaller run")
    args = ap.parse_args()
    a, b = (pd.read_parquet(io.REPO_ROOT / r / "behavior.parquet") for r in (args.run_a,
                                                                           args.run_b))
    out = compare(a, b)
    print(out)
    bad = failures(out, args.tol, args.allow_partial)
    if bad:
        print("MISMATCH:", "; ".join(bad))
        sys.exit(1)
    print("OK: the runs agree")


if __name__ == "__main__":
    main()
