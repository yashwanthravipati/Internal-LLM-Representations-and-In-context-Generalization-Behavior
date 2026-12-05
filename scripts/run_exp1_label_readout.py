"""T-046: which label the model is poised to say, layer by layer (EXPLORATORY).

    uv run python scripts/run_exp1_label_readout.py --run results/<exp1 run with decision states> \
        [--logit-lens] [--layer-step 1]

Needs an Exp 1 behavior run that cached `decision` states, and the model itself (final norm and
unembedding): run it on Modal (`make remote`).

For every prompt and lens layer l (reading state l + 1) at the decision position: the lens
logits of the two labels and the readout margin = logit(correct) - logit(incorrect), under the
J-lens or, with --logit-lens, the logit lens (J = I) as the baseline. Summaries by m x pattern
answer (T-026): the mean margin (95% CI: category bootstrap) and the share of prompts where
the correct label leads, per layer, and for "breaks" prompts the last layer where the correct
label still reliably leads (CI above 0), with whether the two label sets agree in sign there.
The mean is a small leftover of label priors of about +/-1.8 logits that cancel across the
counterbalanced labels, so a crossover without an interval is not supported (2026-12-02 review).
`--from-run` recomputes the summaries from a run's saved readout.parquet (no model).
If the correct label leads in the middle layers and the pattern label takes over late, the
model represents the category and loses it at the readout.

Outputs: readout.parquet, profile.csv, summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_label_readout

from icl_geometry import io
from icl_geometry.analysis.exp1 import category_bootstrap
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.behavior.scoring import label_token_id
from icl_geometry.lens.jlens_wrapper import Lens, state_index
from icl_geometry.lens.readout import token_logits
from icl_geometry.models.loading import load_model
from icl_geometry.plotting import apply_style, save


def profile_and_crossover(long: pd.DataFrame, n_boot: int) -> tuple[pd.DataFrame, dict]:
    """Per (m, pattern answer, layer): mean margin with a category-bootstrap CI, the share
    where the correct label leads, per-label-set means; and for "breaks" prompts per m the last
    layer whose CI lies above 0 and whether the label sets agree in sign there."""
    rows, cross = [], {}
    for (m, pa, layer), g in long.groupby(["m", "pattern_answer", "layer"]):
        d = category_bootstrap({"v": g.readout_margin.to_numpy()}, g.a.to_numpy(),
                               g.b.to_numpy(), lambda mm: mm["v"], n_boot)
        row = {"m": m, "pattern_answer": pa, "layer": layer,
               "mean_margin": g.readout_margin.mean(),
               "mean_margin_ci_low": float(np.nanpercentile(d, 2.5)),
               "mean_margin_ci_high": float(np.nanpercentile(d, 97.5)),
               "correct_leads": float((g.readout_margin > 0).mean()),
               "llm_accuracy": g.correct.mean(), "n": len(g)}
        for ls, h in g.groupby("label_set"):
            row[f"mean_margin_{ls}"] = h.readout_margin.mean()
        rows.append(row)
    prof = pd.DataFrame(rows)
    prof["state"] = prof.layer.map(state_index)
    sets = [c for c in prof if c.startswith("mean_margin_") and not c.endswith(("low", "high"))]
    for m, g in prof[prof.pattern_answer == "breaks"].groupby("m"):
        lead = g[g.mean_margin_ci_low > 0]
        if not len(lead):
            cross[int(m)] = {"layer": None}
            continue
        r = lead.loc[lead.layer.idxmax()]
        signs = {c.removeprefix("mean_margin_"): float(r[c]) for c in sets}
        cross[int(m)] = {"layer": int(r.layer), "ci": [r.mean_margin_ci_low,
                                                       r.mean_margin_ci_high],
                         "label_set_means": signs,
                         "label_sets_agree": bool(all(v > 0 for v in signs.values()))}
    return prof, cross


def add_task(df: pd.DataFrame) -> pd.DataFrame:
    a = df.query_attrs.map(lambda q: q["category"])
    b = [c[1] if c[0] == x else c[0] for c, x in zip(df.category_pair, a, strict=True)]
    return df.assign(a=a, b=b)


def from_run(run_dir: str, n_boot: int) -> None:
    """Recompute profile and crossover from a run's readout.parquet (no model)."""
    d = io.REPO_ROOT / run_dir
    cfg = io.RunConfig.from_yaml(d / "config.yaml")
    src = io.REPO_ROOT / cfg.extra["source"]
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    df = pd.read_parquet(src / "behavior.parquet").merge(prompts, on="prompt_id")
    df = add_task(add_order_columns(df[df.experiment == "exp1"].reset_index(drop=True)))
    long = pd.read_parquet(d / "readout.parquet").merge(
        df[["prompt_id", "m", "pattern_answer", "correct", "a", "b", "label_set"]],
        on="prompt_id")
    prof, cross = profile_and_crossover(long, n_boot)
    out_cfg = io.RunConfig(exp="exp1labelreadout", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc="crossover", extra={"from_run": run_dir, "n_boot": n_boot})
    with io.Run(out_cfg) as run:
        prof.to_csv(run.path("profile.csv"), index=False)
        summ = json.loads((d / "summary.json").read_text())
        summ |= {"from_run": run_dir, "crossover_breaks": cross, "n_boot": n_boot}
        summ.pop("last_layer_correct_leads_on_breaks_by_m", None)
        run.path("summary.json").write_text(json.dumps(summ, indent=2, default=float))
        lines = [f"# Label readout: crossover with intervals ({summ['lens']}, {cfg.model})", "",
                 f"**EXPLORATORY (T-046).** Recomputed from `{run_dir}` (no model). Last lens "
                 "layer where the correct label reliably leads (category-bootstrap 95% CI above "
                 f"0) on prompts whose answer breaks the demo pattern: {cross}.", "",
                 prof.round(3).to_markdown(index=False), ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:4]))
        print("run dir:", run.dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="Exp 1 behavior run with decision states")
    ap.add_argument("--from-run", default=None,
                    help="recompute the summaries from this label-readout run (no model)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--logit-lens", action="store_true")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="random subset, for smoke runs")
    args = ap.parse_args()
    if args.from_run:
        from_run(args.from_run, args.n_boot)
        return
    if not args.run:
        raise SystemExit("--run or --from-run is required")

    src = io.REPO_ROOT / args.run
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    meta = json.loads((src / "metadata.json").read_text())
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    df = pd.read_parquet(src / "behavior.parquet").merge(prompts, on="prompt_id")
    df = add_task(add_order_columns(df[df.experiment == "exp1"].reset_index(drop=True)))
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0).reset_index(drop=True)
    acts, index = io.load_activations(io.repo_path(meta["activation_cache"]), "decision")
    rows = df.prompt_id.map(dict(zip(index.prompt_id, index.row, strict=True))).to_numpy()

    out_cfg = io.RunConfig(exp="exp1labelreadout", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc="logitlens" if args.logit_lens else "jlens",
                           extra=vars(args) | {"source": args.run})
    with io.Run(out_cfg) as run:
        lm = load_model(cfg.model)
        lens = (Lens.logit_lens(cfg.model, lm.n_layers, lm.d_model) if args.logit_lens
                else Lens.load(cfg.model))
        layers = lens.layers[:: args.layer_step]
        labels = sorted(set(df.correct_label) | set(df.incorrect_label))
        ids = [label_token_id(lm.tokenizer, lab) for lab in labels]
        order = np.argsort(rows)  # read the memmap in row order
        logits = np.empty((len(df), len(layers), len(ids)), dtype=np.float32)
        logits[order] = token_logits(lm, lens, acts[rows[order]], layers, ids)
        pos = {lab: i for i, lab in enumerate(labels)}
        ci = df.correct_label.map(pos).to_numpy()
        ii = df.incorrect_label.map(pos).to_numpy()
        n = np.arange(len(df))
        margin = logits[n, :, ci] - logits[n, :, ii]  # [N, L]
        res = pd.DataFrame({
            "prompt_id": np.repeat(df.prompt_id.to_numpy(), len(layers)),
            "layer": np.tile(layers, len(df)),
            "readout_margin": margin.ravel()})
        io.write_parquet(res, run.path("readout.parquet"))

        long = res.merge(df[["prompt_id", "m", "pattern_answer", "correct", "a", "b",
                             "label_set"]], on="prompt_id")
        prof, crossover = profile_and_crossover(long, args.n_boot)
        prof.to_csv(run.path("profile.csv"), index=False)
        summary = {"exploratory": True, "lens": "logit lens" if args.logit_lens else "J-lens",
                   "n_layers": int(lm.n_layers), "layers": layers, "n_prompts": len(df),
                   "crossover_breaks": crossover, "n_boot": args.n_boot}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_label_readout({"labels": run.dir}), run.path("exp1_label_readout.png"))
        lines = [f"# Experiment 1: label readout by layer ({summary['lens']}, {cfg.model})", "",
                 "**EXPLORATORY (T-046).** Decision position; readout margin = lens logit of the "
                 "correct label minus the incorrect one; lens layer l reads state l + 1. Source "
                 f"`{args.run}`, {len(df)} prompts.", "",
                 "Last lens layer where the correct label reliably leads (category-bootstrap "
                 "95% CI above 0) on prompts whose answer breaks the demo pattern: "
                 f"{crossover}.", "",
                 prof.round(3).to_markdown(index=False), "",
                 "![labels](exp1_label_readout.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
