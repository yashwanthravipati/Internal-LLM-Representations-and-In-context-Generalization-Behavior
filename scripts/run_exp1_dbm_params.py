"""D-039 part C: the model's sequence-expectation parameters (Yu & Cohen's Dynamic Belief Model),
with uncertainty, for the comparison with human and animal values (EXPLORATORY; no model run).

    uv run python scripts/run_exp1_dbm_params.py \
        --fit 2B-val results/<2B val run> cf_first \
        --fit 2B-70orders results/<70-order run> margin_first [...] [--n-boot 200]

For each fit (a behavior run and a target: `cf_first`, the content-free margin toward the label
set's first word, which the frozen D-037 prior was fitted to; or `margin_first`, the model's own
log-odds toward it), the two-part DBM of `analysis.observer` (transitions with persistence
alpha_t, label identity with persistence alpha_l, one weight each, one intercept per label set)
is fitted by least squares over a grid of both alphas. The features depend only on the label
sequence, so the fit uses per-(sequence, label set) sums and is exact. Reported per fit: the best
alphas; R^2 profiles (each alpha with the other at its best); category-bootstrap intervals of the
best alphas; each part's share of the fitted prior's variance; and the effective memory
1 / (1 - alpha) in labels (alpha = 1: no forgetting).

With --human (docs/background/human_sequential_values.csv), the published human values are
copied into the run and drawn on the profiles. Outputs: fits.csv, profiles.csv, summary.json,
REPORT.md and the `dbm_params` figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import run_exp1_observer as ro
from make_figures import dbm_params
from run_exp1_lens_observer import json_safe

from icl_geometry import io
from icl_geometry.analysis import observer as ob
from icl_geometry.analysis.exp1 import category_resamples
from icl_geometry.plotting import apply_style, save

GRID = np.round(np.arange(0.02, 1.0001, 0.02), 2)


def group_frame(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Groups (sequence, label set) and each row's group code."""
    key = df.seq.astype(str) + "|" + df.label_set.astype(str)
    codes, uniq = pd.factorize(key, sort=True)
    g = pd.DataFrame({"key": uniq})
    g["seq"] = g.key.str.split("|").str[0]
    g["label_set"] = g.key.str.split("|").str[1]
    return g, codes


def feature_table(seqs: list[str]) -> dict[float, np.ndarray]:
    """alpha -> [n_seq, 2]: the DBM transition part (column 0) at persistence alpha and the
    label-identity part (column 1) at persistence alpha, toward the first word."""
    return {a: ob.sequence_prior_features(seqs, a, a) for a in GRID}


def r2_grid(g: pd.DataFrame, y_sum: np.ndarray, y2_sum: np.ndarray, n: np.ndarray,
            feats: dict) -> np.ndarray:
    """[len(GRID), len(GRID)] R^2 over (alpha_t, alpha_l), from per-group sums (exact: the
    features are constant within a group)."""
    w = n.astype(float)
    ok = w > 0
    mean = y_sum[ok] / w[ok]
    sst = y2_sum[ok].sum() - y_sum[ok].sum() ** 2 / w[ok].sum()
    within = (y2_sum[ok] - y_sum[ok] ** 2 / w[ok]).sum()
    sets = sorted(set(g.label_set))
    D = np.column_stack([(g.label_set == s).to_numpy(float) for s in sets])[ok]
    sw = np.sqrt(w[ok])
    out = np.empty((len(GRID), len(GRID)))
    for i, at in enumerate(GRID):
        ft = feats[at][:, 0][ok]
        for j, al in enumerate(GRID):
            X = np.column_stack([ft, feats[al][:, 1][ok], D])
            beta, *_ = np.linalg.lstsq(X * sw[:, None], mean * sw, rcond=None)
            sse = within + (w[ok] * (mean - X @ beta) ** 2).sum()
            out[i, j] = 1 - sse / sst
    return out


def fit_one(df: pd.DataFrame, target: str, n_boot: int, seed: int = 0) -> dict:
    df = df[np.isfinite(df[target])].reset_index(drop=True)
    g, codes = group_frame(df, target)
    seq_of = {s: i for i, s in enumerate(sorted(set(g.seq)))}
    seqs = sorted(seq_of)
    ft = feature_table(seqs)
    feats = {a: v[[seq_of[s] for s in g.seq]] for a, v in ft.items()}
    y = df[target].to_numpy(float)

    def sums(rows_w):
        return (np.bincount(codes, rows_w * y, len(g)), np.bincount(codes, rows_w * y * y, len(g)),
                np.bincount(codes, rows_w, len(g)))
    R = r2_grid(g, *sums(np.ones(len(df))), feats)
    i, j = np.unravel_index(np.nanargmax(R), R.shape)
    best = {"alpha_t": float(GRID[i]), "alpha_l": float(GRID[j]), "r2": float(R[i, j])}
    # weights and each part's share of the fitted prior's variance at the best alphas
    F = ob.sequence_prior_features(df.seq, best["alpha_t"], best["alpha_l"])
    sets = sorted(set(df.label_set))
    X = np.column_stack([F, *[(df.label_set == s_).to_numpy(float) for s_ in sets]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    model = {"coef": coef}
    parts = {"transitions": coef[0] * F[:, 0], "label identity": coef[1] * F[:, 1]}
    var = {k: float(np.var(v)) for k, v in parts.items()}
    tot = sum(var.values())
    boot = []
    for idx in category_resamples(df, n_boot, seed=seed):
        Rb = r2_grid(g, *sums(np.bincount(idx, minlength=len(df)).astype(float)), feats)
        bi, bj = np.unravel_index(np.nanargmax(Rb), Rb.shape)
        boot.append((GRID[bi], GRID[bj]))
    boot = np.array(boot)
    return {"best": best, "R": R, "n_sequences": len(seqs), "n_prompts": len(df),
            "weights": {"transitions": float(model["coef"][0]),
                        "label identity": float(model["coef"][1])},
            "variance_share": {k: v / tot for k, v in var.items()} if tot else {},
            "alpha_t_ci": [float(np.percentile(boot[:, 0], 2.5)),
                           float(np.percentile(boot[:, 0], 97.5))],
            "alpha_l_ci": [float(np.percentile(boot[:, 1], 2.5)),
                           float(np.percentile(boot[:, 1], 97.5))],
            "share_alpha_t_at_1": float(np.mean(boot[:, 0] >= 1.0)),
            "share_alpha_l_at_min": float(np.mean(boot[:, 1] <= GRID[0]))}


def memory(alpha: float) -> float:
    """Effective memory of the DBM in observations, 1 / (1 - alpha) (inf at alpha = 1)."""
    return float("inf") if alpha >= 1 else 1.0 / (1.0 - alpha)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", nargs=3, action="append", metavar=("NAME", "RUN", "TARGET"),
                    required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--human", default=None,
                    help="CSV of published values (parameter, value, label, source) to plot")
    ap.add_argument("--desc", default="dbm-params")
    args = ap.parse_args()
    fits, prof_rows = [], []
    for name, run, target in args.fit:
        if target not in ("cf_first", "margin_first"):
            raise SystemExit(f"unknown target {target}")
        df, _ = ro.load_runs([run], None)
        res = fit_one(df, target, args.n_boot)
        R = res.pop("R")
        for k, a in enumerate(GRID):
            prof_rows += [{"fit": name, "parameter": "alpha_t", "alpha": a,
                           "r2_max_over_other": float(np.nanmax(R[k, :]))},
                          {"fit": name, "parameter": "alpha_l", "alpha": a,
                           "r2_max_over_other": float(np.nanmax(R[:, k]))}]
        b = res["best"]
        fits.append({"fit": name, "run": run, "target": target, "model": io.RunConfig.from_yaml(
            io.REPO_ROOT / run / "config.yaml").model, "m": sorted(int(x) for x in df.m.unique()),
            **b, "memory_t": memory(b["alpha_t"]), "memory_l": memory(b["alpha_l"]),
            **{k: v for k, v in res.items() if k != "best"}})
        print(name, b, res["alpha_t_ci"], res["alpha_l_ci"], flush=True)
    cfg = io.RunConfig(exp="exp1dbmparams", model="multiple",
                       prompt_set=",".join(r for _, r, _ in args.fit), desc=args.desc,
                       extra={"fits": args.fit, "n_boot": args.n_boot,
                              "human": args.human})
    with io.Run(cfg) as run:
        pd.DataFrame(fits).to_csv(run.path("fits.csv"), index=False)
        pd.DataFrame(prof_rows).to_csv(run.path("profiles.csv"), index=False)
        if args.human:  # the published reference values, copied in so the figure traces here
            pd.read_csv(io.REPO_ROOT / args.human).to_csv(run.path("human_values.csv"),
                                                         index=False)
        summary = {"exploratory": True, "decision": "D-039", "grid": [float(GRID[0]),
                   float(GRID[-1]), 0.02], "fits": fits, "n_boot": args.n_boot,
                   "git": io.git_state()}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        apply_style()
        save(dbm_params({"dbm": run.dir}), run.path("dbm_params.png"))
        show = pd.DataFrame(fits)[["fit", "target", "m", "n_sequences", "alpha_t", "alpha_t_ci",
                                   "alpha_l", "alpha_l_ci", "r2", "memory_t", "memory_l",
                                   "variance_share"]]
        lines = ["# The model's sequence-expectation parameters (DBM, D-039 part C)", "",
                 "**EXPLORATORY.** Grid 0.02-1.00 (step 0.02); intervals: category bootstrap "
                 f"({args.n_boot} draws) of the best alphas. Memory = 1 / (1 - alpha) labels.", "",
                 show.to_markdown(index=False), "", "![dbm](dbm_params.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
