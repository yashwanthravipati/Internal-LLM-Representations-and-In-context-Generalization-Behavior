"""T-041: uncertainty for the H4 rule readout, from saved readout runs (no model is run).

    uv run python scripts/run_exp3_readout_stats.py \
        --runs results/<exp3readout J-lens run> results/<exp3readout logit-lens run>

For each readout run and each layer window (default: the D-021 windows, `query_item` states
5-14 and `decision` states 15-19): the per-prompt rule readout (percentile rank of cued minus
uncued attribute words) is averaged over the window's layers, then

* the mean readout per condition (main / random_label / explicit_rule), and the contrasts
  main - random_label (does the inferred rule appear?) and explicit_rule - random_label (can
  the measure detect a rule at all?);
* the AUROC of the readout for correctness on incongruent main-condition queries, computed
  within each (domain, cued attribute, m) cell and averaged with weights = cell size, so that
  per-cue offsets of the attribute words cannot produce it; the same for the random-label
  control as a reference.

95% CIs from a bootstrap over query items (all prompts of a drawn item come along).
Windows chosen from val data make the val numbers exploratory (D-021).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from icl_geometry import io
from icl_geometry.analysis.prediction import _group_bootstrap
from icl_geometry.lens.jlens_wrapper import state_index

CELL = ["domain", "cued_attr", "m"]


def parse_windows(spec: str) -> dict[str, list[int]]:
    out = {}
    for w in filter(None, spec.split(",")):
        position, span = w.split(":")
        first, last = (int(v) for v in span.split("-"))
        out[position] = list(range(first, last + 1))
    return out


def per_prompt(readout: pd.DataFrame, prompts: pd.DataFrame, position: str,
               states: list[int]) -> pd.DataFrame:
    """Per-prompt readout averaged over a window of *state* indices. `readout.layer` holds lens
    layers; lens layer l reads state l + 1 (`state_index`). Before 2026-11-28 the window was
    compared with lens layers directly, one state too deep."""
    d = readout[(readout.position == position) & readout.layer.map(state_index).isin(states)]
    p = (d.groupby(["prompt_id", *CELL, "condition", "congruent", "correct"]).rule_readout
         .mean().reset_index())
    p["congruent"] = p.congruent.astype(bool)
    return p.merge(prompts[["prompt_id", "query_item"]], on="prompt_id")


def within_cell_auroc(p: pd.DataFrame, condition: str) -> float:
    g = p[(p.condition == condition) & ~p.congruent]
    aucs, ns = [], []
    for _, c in g.groupby(CELL):
        if c.correct.nunique() > 1:
            aucs.append(roc_auc_score(c.correct, c.rule_readout))
            ns.append(len(c))
    return float(np.average(aucs, weights=ns)) if aucs else float("nan")


def statistics(p: pd.DataFrame) -> dict[str, float]:
    mean = p.groupby("condition").rule_readout.mean()
    get = lambda c: float(mean.get(c, np.nan))  # noqa: E731
    return {
        "readout_main": get("main"), "readout_random_label": get("random_label"),
        "readout_explicit_rule": get("explicit_rule"),
        "main_minus_random_label": get("main") - get("random_label"),
        "explicit_minus_random_label": get("explicit_rule") - get("random_label"),
        "auroc_within_cell_main": within_cell_auroc(p, "main"),
        "auroc_within_cell_random_label": within_cell_auroc(p, "random_label"),
    }


def bootstrap(p: pd.DataFrame, n_boot: int, seed: int = 0) -> pd.DataFrame:
    p = p.reset_index(drop=True)
    point = statistics(p)
    boots = [statistics(p.iloc[idx])
             for idx in _group_bootstrap(p.query_item.to_numpy(), n_boot, seed)]
    rows = []
    for k, v in point.items():
        b = np.array([x[k] for x in boots if np.isfinite(x[k])])
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) >= 20 else (np.nan, np.nan)
        rows.append({"statistic": k, "estimate": v, "ci_low": float(lo), "ci_high": float(hi),
                     "n_boot": len(b)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="exp3readout run dirs")
    ap.add_argument("--windows", default="query_item:5-14,decision:15-19",
                    help="position:first-last state index (inclusive), comma-separated (D-021)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    windows = parse_windows(args.windows)
    first = io.RunConfig.from_yaml(io.REPO_ROOT / args.runs[0] / "config.yaml")
    cfg = io.RunConfig(exp="exp3readoutstats", model=first.model, prompt_set=first.prompt_set,
                       desc="h4-stats", extra=vars(args) | {"windows": windows})
    with io.Run(cfg) as run:
        tables = []
        for r in args.runs:
            rcfg = io.RunConfig.from_yaml(io.REPO_ROOT / r / "config.yaml")
            lens = "logit lens" if rcfg.extra.get("logit_lens") else "J-lens"
            prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / rcfg.prompt_set))
            readout = pd.read_parquet(io.REPO_ROOT / r / "readout.parquet")
            for position, layers in windows.items():
                t = bootstrap(per_prompt(readout, prompts, position, layers), args.n_boot)
                t.insert(0, "layers", f"{layers[0]}-{layers[-1]}")
                t.insert(0, "position", position)
                t.insert(0, "lens", lens)
                t.insert(0, "source_run", r)
                tables.append(t)
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(run.path("h4_stats.csv"), index=False)
        run.path("summary.json").write_text(
            json.dumps(table.to_dict("records"), indent=2, default=float))
        lines = [f"# H4 rule readout: uncertainty ({cfg.model})", "",
                 "Readout = percentile rank of the cued minus the uncued attribute words, "
                 "averaged over each window's layers per prompt. AUROC: correctness on "
                 "incongruent queries, within domain × cued attribute × m, size-weighted. 95% "
                 f"CIs: bootstrap over query items ({args.n_boot} draws). Windows from D-021; "
                 "on val they are exploratory.", "",
                 table.drop(columns=["source_run", "n_boot"]).round(4).to_markdown(index=False),
                 "", "Source runs: " + ", ".join(f"`{r}`" for r in args.runs)]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
