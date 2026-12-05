"""Where the theory-model gap comes from: the gap split by demo order (EXPLORATORY).

    uv run python scripts/run_exp1_gap.py --order results/<exp1order run> \
        --align results/<readoutalign run on the same behavior>

No model is run. The order run (run_exp1_order.py) names the behavior run, the prompt-level run
(prototype learner on each prompt's own demos, neutral reps) and the Exp 1 analysis run (Eq. 1
error per task at its selected layer). The readout-alignment run gives an out-of-fold linear
decoder's score per prompt at its reported state per position (fixed from val on test).

Per cell (m x pattern answer: the correct answer continues / breaks an alternating or blocked
label sequence, or there is no simple pattern; and per m overall), the error rate of:

* the LLM (1 - accuracy; also its soft error, the D-016 task measure);
* the theory: Eq. 1 error of the prompt's task;
* the prototype learner on the prompt's own demos (neutral representations);
* the linear decoder on the LLM's own state, at the answer position and at the query item.

The theory gap of a cell is the LLM's error minus the theory's. Because every pattern answer
is equally common at m = 2 (balanced design, D-028), the m-level gap is the prompt-weighted sum
of the cell gaps, and each cell's share of it is reported. The same table is given per pair
type (animate vs inanimate, other unrelated, related), the midterm feedback's "easy contrasts",
and per exact label sequence at the smallest m.
95% CIs: bootstrap over categories (prompts share categories).

Exploratory: designed after the test results were seen (D-023 lists the gap as secondary).

Outputs: gap.csv, gap_by_pair_type.csv, gap_by_sequence.csv, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from make_figures import exp1_gap
from run_exp1_analysis import load_behavior

from icl_geometry import io
from icl_geometry.analysis.exp1 import category_resamples
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import load_domains

TASK = ["a", "b", "m"]
ERRORS = ["llm_error", "llm_soft_error", "theory_error", "prototype_error"]


def load_prompts(order: str, align: str) -> tuple[pd.DataFrame, dict]:
    od = io.REPO_ROOT / order
    ocfg = io.RunConfig.from_yaml(od / "config.yaml").extra
    df = pd.read_parquet(od / "prompts.parquet")
    prompts, beh = load_behavior(ocfg["behavior"])
    p = prompts.merge(beh[["prompt_id", "correct"]], on="prompt_id")
    first = {k: v[0] for k, v in load_domains()["label_sets"].items()}
    p["y_first"] = p.correct_label == p.label_set.map(first)
    df = df.merge(p[["prompt_id", "correct", "y_first"]], on="prompt_id", how="left",
                  validate="one_to_one")

    # Eq. 1 error per task, at the order run's theory layer and split
    th = pd.read_parquet(io.REPO_ROOT / ocfg["exp1"] / "tasks.parquet")
    th = th[(th.layer == ocfg["theory_layer"]) & (th.split == ocfg["split"])]
    df = df.merge(th[[*TASK, "theory_error"]], on=TASK, how="left", validate="many_to_one")

    # prototype learner on the prompt's own demos (neutral reps)
    pl = pd.read_parquet(io.REPO_ROOT / ocfg["prompt_level"] / "prompts.parquet",
                         columns=["prompt_id", "proto_margin"])
    df = df.merge(pl, on="prompt_id", how="left", validate="one_to_one")

    # decoder on the LLM's own states, at each position's reported state
    ad = io.REPO_ROOT / align
    acfg = io.RunConfig.from_yaml(ad / "config.yaml").extra
    if [acfg["source"]] != list(ocfg["behavior"]):
        raise SystemExit(f"{align} decodes {acfg['source']}, not {ocfg['behavior']}")
    asum = json.loads((ad / "summary.json").read_text())
    sc = pd.read_parquet(ad / "scores.parquet")
    states = {}
    for pos, b in asum["best_state_by_position"].items():
        s = sc[(sc.position == pos) & (sc.state == b["state"])]
        df = df.merge(s[["prompt_id", "score"]].rename(columns={"score": f"_score_{pos}"}),
                      on="prompt_id", how="left", validate="one_to_one")
        df[f"decoder_error_{pos}"] = ((df[f"_score_{pos}"] > 0) != df.y_first).astype(float)
        states[pos] = int(b["state"])
    if df[["correct", "theory_error", "proto_margin",
           *[f"_score_{p}" for p in states]]].isna().any().any():
        raise SystemExit("the runs do not cover the same prompts")
    df["llm_error"] = 1 - df.correct.astype(float)
    df["llm_soft_error"] = df.soft_error
    df["prototype_error"] = (df.proto_margin <= 0).astype(float)
    pls = json.loads((io.REPO_ROOT / ocfg["prompt_level"] / "summary.json").read_text())
    info = {"split": ocfg["split"], "behavior": ocfg["behavior"], "exp1": ocfg["exp1"],
            "theory_layer": int(ocfg["theory_layer"]), "prompt_level": ocfg["prompt_level"],
            "prototype_layer": pls.get("selected_layer"),
            "decoder_states": states, "decoder_state_source": asum.get("state_source")}
    return df.drop(columns=[c for c in df if c.startswith("_score_")]), info


def cell_table(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Cell means, the per-m overall row (pattern_answer = 'all'), gaps and shares."""
    cells = df.groupby([*by, "m", "pattern_answer"])[cols].mean()
    cells["n"] = df.groupby([*by, "m", "pattern_answer"]).size()
    tot = df.groupby([*by, "m"])[cols].mean()
    tot["n"] = df.groupby([*by, "m"]).size()
    tot = tot.assign(pattern_answer="all").set_index("pattern_answer", append=True)
    t = pd.concat([cells, tot]).sort_index()
    t["theory_gap"] = t.llm_error - t.theory_error
    for c in cols:
        if c.startswith("decoder_error_"):
            t[f"decoder_gap_{c.removeprefix('decoder_error_')}"] = t.llm_error - t[c]
    # share of the m-level theory gap: (n_cell / n_m) * gap_cell / gap_m
    m_rows = t.xs("all", level="pattern_answer")
    n_m = m_rows.n.reindex(t.index.droplevel("pattern_answer")).to_numpy()
    gap_m = m_rows.theory_gap.reindex(t.index.droplevel("pattern_answer")).to_numpy()
    t["share_of_gap"] = t.n / n_m * t.theory_gap / gap_m
    return t


def with_cis(df: pd.DataFrame, by: list[str], cols: list[str], n_boot: int,
             report: list[str]) -> pd.DataFrame:
    point = cell_table(df, by, cols)
    draws = [cell_table(df.iloc[i], by, cols)[report] for i in category_resamples(df, n_boot)]
    boot = pd.concat(draws, keys=range(len(draws)), names=["draw"])
    lo = boot.groupby(level=list(range(1, boot.index.nlevels))).quantile(0.025)
    hi = boot.groupby(level=list(range(1, boot.index.nlevels))).quantile(0.975)
    out = point.copy()
    for c in report:
        out[f"{c}_ci_low"], out[f"{c}_ci_high"] = lo[c], hi[c]
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", required=True, help="exp1order run (run_exp1_order.py)")
    ap.add_argument("--align", required=True, help="readoutalign run on the same behavior")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--desc", default="gap")
    args = ap.parse_args()

    df, info = load_prompts(args.order, args.align)
    dec = [f"decoder_error_{p}" for p in info["decoder_states"]]
    cols = ERRORS + dec
    report = ["llm_error", "theory_error", "theory_gap", "share_of_gap",
              *[f"decoder_gap_{p}" for p in info["decoder_states"]]]
    model = pd.read_parquet(io.REPO_ROOT / info["behavior"][0] / "behavior.parquet",
                            columns=["model"]).model.iloc[0]
    cfg = io.RunConfig(exp="exp1gap", model=model, prompt_set=",".join(info["behavior"]),
                       desc=args.desc, extra=vars(args) | info)
    with io.Run(cfg) as run:
        gap = with_cis(df, [], cols, args.n_boot, report)
        gap.to_csv(run.path("gap.csv"), index=False)
        bypt = with_cis(df, ["pair_type"], cols, args.n_boot, ["theory_gap", "share_of_gap"])
        bypt.to_csv(run.path("gap_by_pair_type.csv"), index=False)
        m0 = int(df.m.min())  # every label sequence of the smallest m
        byseq = (df[df.m == m0].groupby(["seq", "pattern", "pattern_answer"])
                 [["llm_error", "theory_error", *dec]].mean())
        byseq["n"] = df[df.m == m0].groupby(["seq", "pattern", "pattern_answer"]).size()
        byseq = byseq.reset_index().assign(m=m0)
        byseq.to_csv(run.path("gap_by_sequence.csv"), index=False)

        def row(m, pa):
            r = gap[(gap.m == m) & (gap.pattern_answer == pa)]
            return r.iloc[0].to_dict() if len(r) else None

        ms = sorted(int(m) for m in gap.m.unique())
        summary = {"exploratory": True, **info, "n_prompts": len(df),
                   "cells": {f"m={m} {pa}": row(m, pa) for m in ms
                             for pa in ("all", "continues", "breaks", "none") if row(m, pa)}}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_gap({"gap": run.dir}), run.path("exp1_gap.png"))

        def fmt(r, c):
            return (f"{r[c]:.3f} [{r[f'{c}_ci_low']:.3f}, {r[f'{c}_ci_high']:.3f}]"
                    if f"{c}_ci_low" in r else f"{r[c]:.3f}")

        show = ["m", "pattern_answer", "n", "llm_error", "llm_soft_error", "theory_error",
                "prototype_error", *dec, "theory_gap", "theory_gap_ci_low",
                "theory_gap_ci_high", "share_of_gap", "share_of_gap_ci_low",
                "share_of_gap_ci_high"]
        lines = [
            f"# Experiment 1: where the theory-model gap comes from ({model})", "",
            "**EXPLORATORY: designed after the test results were seen.** "
            f"Split {info['split']}; behavior {', '.join(f'`{b}`' for b in info['behavior'])} "
            f"({len(df)} prompts). Theory: `{info['exp1']}` (layer {info['theory_layer']}). "
            f"Prototype learner on each prompt's own demos: `{info['prompt_level']}` (layer "
            f"{info['prototype_layer']}). Decoder: "
            f"`{args.align}`, states {info['decoder_states']} "
            f"({info['decoder_state_source']}). 95% CIs: bootstrap over categories "
            f"({args.n_boot} draws).", "",
            "Error rates (1 - accuracy) per cell. Theory gap = LLM error - Eq. 1 error; share = "
            "the cell's part of the m-level gap (prompt-weighted).", "",
            gap[show].round(3).to_markdown(index=False), "", "Headlines:", ""]
        for m in ms:
            a = row(m, "all")
            lines.append(f"- m = {m}: LLM error {fmt(a, 'llm_error')}, theory "
                         f"{a['theory_error']:.3f}, gap {fmt(a, 'theory_gap')}.")
            for pa in ("continues", "breaks", "none"):
                r = row(m, pa)
                if r:
                    lines.append(f"  - {pa}: LLM {r['llm_error']:.3f}, decoder at the answer "
                                 f"position {r.get('decoder_error_decision', float('nan')):.3f}; "
                                 f"gap {fmt(r, 'theory_gap')}, share of the m = {m} gap "
                                 f"{fmt(r, 'share_of_gap')}.")
        lines += ["", "Reading the shares: they split the m-level gap by cell (prompt-weighted). "
                  "They are an accounting split, not a causal one: prompts with no simple label "
                  "pattern have a gap close to the m-level gap on their own, while the order "
                  "effect mostly moves errors between the continues and breaks cells. The "
                  "error here is hard (1 - accuracy), as Eq. 1's error is; with the soft error "
                  "the shares differ.", "",
                  f"## By label sequence (m = {m0}; 1 = the correct label)", "",
                  byseq.round(3).to_markdown(index=False), "",
                  "## By pair type (easy contrasts: animate vs inanimate)", "",
                  bypt[["pair_type", "m", "pattern_answer", "n", "llm_error", "theory_error",
                        "theory_gap", "theory_gap_ci_low", "theory_gap_ci_high",
                        "share_of_gap"]].round(3).to_markdown(index=False), "",
                  "![gap](exp1_gap.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
