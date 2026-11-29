"""T-046: which label the model is poised to say, layer by layer (EXPLORATORY).

    uv run python scripts/run_exp1_label_readout.py --run results/<exp1 run with decision states> \
        [--logit-lens] [--layer-step 1]

Needs an Exp 1 behavior run that cached `decision` states, and the model itself (final norm and
unembedding): run it on Modal (`make remote`).

For every prompt and lens layer l (reading state l + 1) at the decision position: the lens
logits of the two labels and the readout margin = logit(correct) - logit(incorrect), under the
J-lens or, with --logit-lens, the logit lens (J = I) as the baseline. Summaries by m x pattern
answer (T-026): the mean margin and the share of prompts where the correct label leads, per
layer, and for "breaks" prompts the last layer where the correct label still leads on average.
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
from icl_geometry.analysis.order import add_order_columns
from icl_geometry.behavior.scoring import label_token_id
from icl_geometry.lens.jlens_wrapper import Lens, state_index
from icl_geometry.lens.readout import token_logits
from icl_geometry.models.loading import load_model
from icl_geometry.plotting import apply_style, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Exp 1 behavior run with decision states")
    ap.add_argument("--logit-lens", action="store_true")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="random subset, for smoke runs")
    args = ap.parse_args()

    src = io.REPO_ROOT / args.run
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    meta = json.loads((src / "metadata.json").read_text())
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    df = pd.read_parquet(src / "behavior.parquet").merge(prompts, on="prompt_id")
    df = add_order_columns(df[df.experiment == "exp1"].reset_index(drop=True))
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0).reset_index(drop=True)
    acts, index = io.load_activations(io.REPO_ROOT / meta["activation_cache"], "decision")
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

        long = res.merge(df[["prompt_id", "m", "pattern_answer", "correct"]], on="prompt_id")
        prof = (long.groupby(["m", "pattern_answer", "layer"])
                .agg(mean_margin=("readout_margin", "mean"),
                     correct_leads=("readout_margin", lambda v: float((v > 0).mean())),
                     llm_accuracy=("correct", "mean"), n=("readout_margin", "size"))
                .reset_index())
        prof["state"] = prof.layer.map(state_index)
        prof.to_csv(run.path("profile.csv"), index=False)
        crossover = {}
        for m, g in prof[prof.pattern_answer == "breaks"].groupby("m"):
            lead = g[g.mean_margin > 0]
            crossover[int(m)] = int(lead.layer.max()) if len(lead) else None
        summary = {"exploratory": True, "lens": "logit lens" if args.logit_lens else "J-lens",
                   "n_layers": int(lm.n_layers), "layers": layers, "n_prompts": len(df),
                   "last_layer_correct_leads_on_breaks_by_m": crossover}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_label_readout({"labels": run.dir}), run.path("exp1_label_readout.png"))
        lines = [f"# Experiment 1: label readout by layer ({summary['lens']}, {cfg.model})", "",
                 "**EXPLORATORY (T-046).** Decision position; readout margin = lens logit of the "
                 "correct label minus the incorrect one; lens layer l reads state l + 1. Source "
                 f"`{args.run}`, {len(df)} prompts.", "",
                 "Last lens layer where the correct label leads on average on prompts whose "
                 f"answer breaks the demo pattern: {crossover}.", "",
                 prof.round(3).to_markdown(index=False), "",
                 "![labels](exp1_label_readout.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
