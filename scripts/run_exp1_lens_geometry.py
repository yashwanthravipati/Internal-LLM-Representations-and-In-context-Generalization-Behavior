"""Method A, step 2 (D-024; T-047): does geometry in what the model can verbalize predict
in-context difficulty better than full-state geometry? (EXPLORATORY until frozen on val.)

    uv run python scripts/run_exp1_lens_geometry.py --model Qwen/Qwen3.5-2B-Base \
        --behavior results/<exp1 behavior run> --knowledge qwen3.5-2b-base

Reads the neutral cache, the lens codes of make_lens_codes.py (step 1) and the behavior; no
model is run. Representations of each item at each lens layer:

* full: the neutral state (carrier mean)
* jspace / jspace_logit: its J-space component under the J-lens / the logit lens
* concepts / concepts_logit: its lens scores over the concept vocabulary
* jspace_random_<s>: the same pursuit (k atoms, non-negative) over a dictionary of random unit
  atoms of the same size: the sparsity-matched control for jspace
* pca_<r> / random_<r>_<s>: the neutral state projected on its top r principal components /
  on random r-dimensional subspaces, r = the size of the concept code (concept scores are a
  linear map to r dimensions, so these are its dimension-matched baselines). The J-space
  components are sparse but jointly span the whole item space (rank = items - 1), so a
  rank-matched projection equalled `full` (2026-12-02 review); their control is
  jspace_random. `effective_dim` (participation ratio) is reported for every representation.

For each: Eq. 1 theory per task (D-016 statistic: Spearman rho within m with the LLM's soft
error, category-bootstrap CI), and the prompt-level learners (T-025) used with demo order to
predict the LLM's margin out of fold (T-026's design). The layer per representation is the one
with the highest rho on these data (or, with --select-from, on the val run); the rho difference
to `full` at the selected layers comes with a paired category bootstrap (D-023 P6, method A).

`full` is also evaluated (theory only) at every other state, so its selected layer is chosen
from all states as in P1, not only from the lens layers: the baseline is as strong as P1's
(review B4). `layer` is the lens layer throughout (lens layer l reads state l + 1); `state` is
the state index, as in run_exp1_analysis.py.

Outputs: comparison.csv, tasks.parquet (SNR and theory error per representation, layer and
task, input to run_exp1_sequence_theory.py), summary.json, REPORT.md and a figure.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from make_figures import exp1_lens_geometry
from run_exp1_analysis import load_behavior, neutral_reps

from icl_geometry import io
from icl_geometry.analysis.exp1 import (
    _merged,
    category_resamples,
    llm_task_errors,
    spearman_within,
    split_half_frame,
    theory_table,
)
from icl_geometry.analysis.order import add_order_columns, cv_predictions, design
from icl_geometry.analysis.prompt_level import MARGINS, prompt_margins
from icl_geometry.geometry.subspaces import pca_basis, random_basis
from icl_geometry.lens.jspace import gradient_pursuit
from icl_geometry.plotting import apply_style, save
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

TASK = ["a", "b", "m"]


def effective_dim(X: np.ndarray) -> float:
    """Participation ratio of the centered rows' covariance spectrum."""
    s2 = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    return float(s2.sum() ** 2 / (s2**2).sum())


def random_pursuit(H: np.ndarray, n_atoms: int, k: int, seed: int) -> np.ndarray:
    """Reconstruction of H by non-negative gradient pursuit (k atoms) over n_atoms random unit
    atoms: the J-space pursuit with the lens taken out."""
    import torch

    rng = np.random.default_rng(seed)
    atoms = rng.standard_normal((n_atoms, H.shape[1])).astype(np.float32)
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    code = gradient_pursuit(torch.from_numpy(H.astype(np.float32)), torch.from_numpy(atoms), k)
    return code.recon.numpy().astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--behavior", nargs="+", required=True)
    ap.add_argument("--codes", default=None, help="lens-code dir (default: the one made from "
                    "the model's latest neutral cache)")
    ap.add_argument("--knowledge", default=None, help="as for run_exp1_analysis.py")
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=2000)  # D-023 P6 needs >= 2000
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--select-from", default=None, help="a lens-geometry run on val: use its "
                    "selected layer per representation (confirmatory mode, D-023 P6)")
    ap.add_argument("--desc", default="lens-geometry")
    args = ap.parse_args()

    prompts, beh = load_behavior(args.behavior)
    prompts = prompts[prompts.experiment == "exp1"]
    if prompts.split.nunique() != 1:
        raise SystemExit(f"behavior spans several splits: {sorted(prompts.split.unique())}")
    df = add_order_columns(_merged(prompts, beh).reset_index(drop=True))
    tasks = llm_task_errors(prompts, beh)
    states, row_of, neutral_dir = neutral_reps(args.model)
    codes_dir = (io.REPO_ROOT / args.codes if args.codes else
                 io.CACHE_DIR / io.model_short_name(args.model) / f"lenscodes_{neutral_dir.name}")
    meta = json.loads((codes_dir / "meta.json").read_text())
    if io.repo_path(meta["neutral_cache"]).resolve() != neutral_dir.resolve():
        raise SystemExit("the lens codes were made from a different neutral cache")
    code_items = pd.read_parquet(codes_dir / "items.parquet").item.tolist()
    code_row = {it: i for i, it in enumerate(code_items)}
    pool = exp1_items(PromptConfig(name="x", experiment="exp1", split="val",
                                   knowledge=args.knowledge), load_domains())
    cats = sorted(set(tasks.a) | set(tasks.b))
    category_items = {c: list(pool[pool.category == c].item) for c in cats}
    used = set(df.query_item) | {d["item"] for ds in df.demos for d in ds}
    items = sorted(used | {i for its in category_items.values() for i in its})
    missing = [i for i in items if i not in code_row]
    if missing:
        raise SystemExit(f"{len(missing)} items have no lens code (e.g. {missing[:3]})")
    pos = {it: i for i, it in enumerate(items)}
    rows_code = np.array([code_row[i] for i in items])
    rows_state = np.array([row_of[i] for i in items])
    ceiling = split_half_frame(df, "soft_error")

    cfg = io.RunConfig(exp="exp1lensgeom", model=args.model, prompt_set=",".join(args.behavior),
                       desc=args.desc, extra=vars(args) | {"codes": str(codes_dir),
                                                           "neutral_cache": str(neutral_dir)})
    with io.Run(cfg) as run:
        per_rep, rows = [], []
        for layer, state in zip(meta["layers"], meta["states"], strict=True):
            z = np.load(codes_dir / f"layer_{layer}.npz")
            H = np.asarray(states[rows_state, :, state], dtype=np.float64).mean(1)
            reps = {"full": H,
                    "jspace": z["recon_jlens"][rows_code].astype(np.float64),
                    "jspace_logit": z["recon_logit"][rows_code].astype(np.float64),
                    "concepts": z["scores_jlens"][rows_code].astype(np.float64),
                    "concepts_logit": z["scores_logit"][rows_code].astype(np.float64)}
            for s in range(args.n_random):
                reps[f"jspace_random_{s}"] = random_pursuit(
                    H, int(meta.get("vocab_size", 8000)), int(meta.get("k", 25)),
                    seed=1000 * layer + s)
            r = min(reps["concepts"].shape[1], H.shape[1])
            reps[f"pca_{r}"] = H @ pca_basis(H, r)
            for s in range(args.n_random):
                reps[f"random_{r}_{s}"] = H @ random_basis(H.shape[1], r, s)
            for name, R in reps.items():
                th = theory_table({c: R[[pos[i] for i in its]]
                                   for c, its in category_items.items()}, tasks[TASK])
                th = th.merge(tasks[[*TASK, "soft_error"]], on=TASK)
                per_rep.append(th[[*TASK, "snr", "theory_error"]].assign(
                    representation=name, layer=layer, state=state))
                mg = prompt_margins(df, R, pos, category_items)
                d = df.join(mg)
                sets = design(d, list(MARGINS))
                pred = cv_predictions(d, "margin", {"order + geometry": sets["order + geometry"]},
                                      n_folds=args.n_folds)["order + geometry"].to_numpy()
                y = d.margin.to_numpy()
                rows.append({"representation": name, "layer": layer, "state": state,
                             "dim": R.shape[1], "effective_dim": effective_dim(R),
                             "rho_within_m": spearman_within(th, "theory_error", "soft_error"),
                             "r2_order_geometry": float(1 - np.mean((y - pred) ** 2) / np.var(y)),
                             "answer_agreement": float(np.mean((pred > 0) == d.correct)),
                             "prototype_accuracy": float((mg.proto_margin > 0).mean())})
                print(rows[-1], flush=True)
        for state in sorted(set(range(states.shape[2])) - set(meta["states"])):
            H = np.asarray(states[rows_state, :, state], dtype=np.float64).mean(1)
            th = theory_table({c: H[[pos[i] for i in its]] for c, its in category_items.items()},
                              tasks[TASK])
            th = th.merge(tasks[[*TASK, "soft_error"]], on=TASK)
            per_rep.append(th[[*TASK, "snr", "theory_error"]].assign(
                representation="full", layer=state - 1, state=state))
            rows.append({"representation": "full", "layer": state - 1, "state": state,
                         "dim": H.shape[1],
                         "rho_within_m": spearman_within(th, "theory_error", "soft_error"),
                         "r2_order_geometry": np.nan, "answer_agreement": np.nan,
                         "prototype_accuracy": np.nan})
        comp = pd.DataFrame(rows)
        tt = pd.concat(per_rep, ignore_index=True)
        tt["split"] = df.split.iloc[0]
        io.write_parquet(tt, run.path("tasks.parquet"))

        # selected layer per representation, and the paired rho difference to full
        if args.select_from:  # layers fixed on val; nothing is chosen on these data
            io.require_val_source(args.select_from, args.model, "--select-from")
            sel = json.loads((io.REPO_ROOT / args.select_from / "summary.json").read_text())[
                "selected_layer_by_representation"]
            sel = {k: int(v) for k, v in sel.items() if k in set(comp.representation)}
        else:
            sel = {n: int(g.loc[g.rho_within_m.idxmax(), "layer"]) for n, g in
                   comp.groupby("representation")}
        base = tasks[[*TASK, "soft_error"]]

        def at(rep):
            t = tt[(tt.representation == rep) & (tt.layer == sel[rep])]
            return base.merge(t[[*TASK, "theory_error"]], on=TASK)

        full = at("full")
        diffs = {}
        for name in sel:
            if name == "full":
                continue
            t = at(name).merge(full[[*TASK, "theory_error"]], on=TASK, suffixes=("", "_full"))
            boots = np.array([spearman_within(t.iloc[i], "theory_error", "soft_error")
                              - spearman_within(t.iloc[i], "theory_error_full", "soft_error")
                              for i in category_resamples(t, args.n_boot)])
            boots = boots[np.isfinite(boots)]  # the CI and p use the same draws
            diffs[name] = {"layer": sel[name], "layer_full": sel["full"],
                           "rho": spearman_within(t, "theory_error", "soft_error"),
                           "rho_full": spearman_within(t, "theory_error_full", "soft_error"),
                           "difference_ci95": [float(np.percentile(boots, 2.5)),
                                               float(np.percentile(boots, 97.5))],
                           "p_le_0": float((1 + np.sum(boots <= 0)) / (1 + len(boots))),
                           "n_boot": len(boots)}
        comp["selected"] = [sel[r] == ly for r, ly in zip(comp.representation, comp.layer,
                                                          strict=True)]
        comp.to_csv(run.path("comparison.csv"), index=False)
        summary = {"exploratory": args.select_from is None, "split": df.split.iloc[0],
                   "selected_layer_by_representation": sel, "select_from": args.select_from,
                   "noise_ceiling": ceiling, "differences_to_full": diffs,
                   "variance_explained": meta["variance_explained"], "codes": str(codes_dir)}
        run.path("summary.json").write_text(json.dumps(summary, indent=2, default=float))
        apply_style()
        save(exp1_lens_geometry({"lensgeom": run.dir}), run.path("exp1_lens_geometry.png"))
        dt = pd.DataFrame([{"representation": k, **{kk: v for kk, v in d.items()
                                                     if kk != "difference_ci95"},
                            "diff_ci_low": d["difference_ci95"][0],
                            "diff_ci_high": d["difference_ci95"][1]} for k, d in diffs.items()])
        lines = [f"# Experiment 1: geometry in what the model can verbalize ({args.model})", "",
                 ("**EXPLORATORY (D-024, method A): layers selected on the same data.** "
                  if args.select_from is None else
                  f"**Layers fixed on val (`{args.select_from}`).** ") +
                 f"Behavior {', '.join(f'`{b}`' for b in args.behavior)}; lens codes "
                 f"`{codes_dir}`; noise ceiling rho {ceiling['rho_ceiling']:.3f}.", "",
                 "## Theory vs LLM error at each representation's selected layer, against full "
                 "states (paired category bootstrap)", "", dt.round(3).to_markdown(index=False),
                 "", "## All representations and layers", "",
                 comp.round(3).to_markdown(index=False), "",
                 "![lens geometry](exp1_lens_geometry.png)", ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:8]))
        print("run dir:", run.dir)


if __name__ == "__main__":
    main()
