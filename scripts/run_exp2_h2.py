"""T-032: layer-wise H2 test (representational shift vs readout selection), relative to the
random-label control.

    uv run python scripts/run_exp2_h2.py --run results/<exp2 run with cached activations>

Writes a new results/<run_id>/ with h2_metrics.parquet, H2_REPORT.md and the key figure.

`--windows` gives the layer windows (state indices, inclusive) for the H2 statistics: the
mean ΔSNR_cued and ΔSNR_cued - ΔSNR_uncued over the window, with jackknife CIs over query items
and a permutation test in which each main prompt and its random-label twin swap labels (review
B1; `--null group` gives the older within-group shuffle). The default windows were fixed from
the 2B-Base val run on 2026-11-10 (D-021); on val they are therefore exploratory, and they must
not be changed for the test run.

`--groups-from <val behavior run>` keeps only the (domain, cued attribute, m) groups that the
val run has (review B6: the test set adds countries x {coast, continent} at m = 8, which val
lacks, and P4's margin delta was estimated on the val groups; D-023 uses the val groups).

Cost: one evaluation per bootstrap draw, permutation and query item (jackknife). P3 needs the
permutation test only at the decision window and P4 only the jackknife at the query-item window,
so the test run uses `--perm-positions decision --n-boot 0` (RUNBOOK §5).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis.exp2 import layer_profile
from icl_geometry.analysis.robustness import h2_window
from icl_geometry.plotting import INK_MUTED, SERIES, apply_style, plt, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir with behavior + activation cache")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--group-by", default="domain,cued_attr,m")
    ap.add_argument("--windows", default="query_item:5-14,decision:15-19",
                    help="position:first-last state index (inclusive), comma-separated (D-021)")
    ap.add_argument("--n-boot", type=int, default=200,
                    help="item-bootstrap draws (percentile CI, biased upward; comparison only)")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--null", default="twin", choices=["twin", "group"],
                    help="permutation null: swap within main/random-label twins (default) or "
                    "shuffle within groups")
    ap.add_argument("--perm-positions", default="query_item,decision",
                    help="window positions that get the permutation test")
    ap.add_argument("--equivalence-delta", type=float, default=None,
                    help="margin for the query-item equivalence test (D-023 P4: 0.0085)")
    ap.add_argument("--groups-from", default=None,
                    help="behavior run (val): keep only the groups its prompt set has")
    ap.add_argument("--no-jackknife", action="store_true",
                    help="skip the jackknife intervals (one evaluation per query item; T-036)")
    # ICL_N_CPUS: the cores the Modal runner reserved; the container itself reports the host's
    # CPUs (32 for 16 reserved), which oversubscribed the workers 2x
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("ICL_N_CPUS", 0))
                    or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                        else -1),
                    help="parallel workers for the window statistics (default: usable CPUs)")
    args = ap.parse_args()
    import joblib
    print(f"CPUs: os.cpu_count={os.cpu_count()}, joblib.cpu_count={joblib.cpu_count()}, "
          f"n_jobs={args.n_jobs}", flush=True)
    windows = {}
    for w in filter(None, args.windows.split(",")):
        position, span = w.split(":")
        first, last = (int(v) for v in span.split("-"))
        windows[position] = list(range(first, last + 1))
    src = io.REPO_ROOT / args.run
    meta_run = json.loads((src / "metadata.json").read_text())
    cfg = io.RunConfig.from_yaml(src / "config.yaml")
    prompts = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / cfg.prompt_set))
    beh = pd.read_parquet(src / "behavior.parquet")
    cache = io.REPO_ROOT / meta_run["activation_cache"]
    group_cols = tuple(args.group_by.split(","))
    keep_groups = None
    if args.groups_from:
        gcfg = io.RunConfig.from_yaml(io.REPO_ROOT / args.groups_from / "config.yaml")
        gp = pd.DataFrame(io.read_jsonl(io.REPO_ROOT / gcfg.prompt_set))
        gp = gp[gp.condition.isin(["main", "random_label"])]
        keep_groups = set(gp[list(group_cols)].itertuples(index=False, name=None))

    out_cfg = io.RunConfig(exp="exp2h2", model=cfg.model, prompt_set=cfg.prompt_set,
                           desc="h2", extra={"source_run": args.run, "group_by": group_cols,
                                             "windows": windows, "n_boot": args.n_boot,
                                             "n_perm": args.n_perm, "null": args.null,
                                             "perm_positions": args.perm_positions,
                                             "equivalence_delta": args.equivalence_delta,
                                             "groups_from": args.groups_from,
                                             "jackknife": not args.no_jackknife})
    with io.Run(out_cfg) as run:
        frames, wstats = [], []
        for position in ("query_item", "decision"):
            acts, index = io.load_activations(cache, position)
            meta = index.merge(prompts, on="prompt_id").merge(beh, on="prompt_id")
            meta = meta.sort_values("row").reset_index(drop=True)
            assert (meta.row.to_numpy() == np.arange(len(meta))).all()
            if keep_groups is not None:
                sel = np.array([t in keep_groups for t in
                                meta[list(group_cols)].itertuples(index=False, name=None)])
                print(f"{position}: keeping {sel.sum()} of {len(sel)} prompts in the "
                      f"{len(keep_groups)} groups of {args.groups_from}", flush=True)
                acts, meta = acts[np.flatnonzero(sel)], meta[sel].reset_index(drop=True)
            layers = list(range(0, acts.shape[1], args.layer_step))
            t0 = time.time()
            prof = layer_profile(acts, meta, layers, group_cols)
            print(f"{position} layer profile: {time.time() - t0:.0f} s", flush=True)
            prof["position"] = position
            frames.append(prof)
            if position in windows:
                Xs = [np.asarray(acts[:, layer], dtype=np.float64) for layer in windows[position]]
                t0 = time.time()
                n_perm = args.n_perm if position in args.perm_positions.split(",") else 0
                w = h2_window(Xs, meta, args.n_boot, n_perm, group_cols=group_cols,
                              n_jobs=args.n_jobs, verbose=True,
                              jackknife=not args.no_jackknife,
                              equivalence_delta=(args.equivalence_delta
                                                 if position == "query_item" else None),
                              null=args.null)
                print(f"{position} window: {time.time() - t0:.0f} s", flush=True)
                if n_perm and (w.n_unpaired > 0).any():
                    print(f"WARNING: {int(w.n_unpaired.iloc[0])} main/random-label prompts "
                          "have no twin and keep their label in every permutation", flush=True)
                w.insert(0, "layers", f"{windows[position][0]}-{windows[position][-1]}")
                w.insert(0, "position", position)
                wstats.append(w)
                print(w.round(4).to_string(index=False), flush=True)
        wstats = pd.concat(wstats, ignore_index=True) if wstats else pd.DataFrame()
        wstats.to_csv(run.path("h2_windows.csv"), index=False)
        beh_groups = (meta.assign(congruent=meta.congruent.astype(bool))
                      .groupby([*group_cols, "condition", "congruent"]).correct
                      .agg(accuracy="mean", n="size").reset_index())
        beh_groups.to_csv(run.path("behavior_by_group.csv"), index=False)
        df = pd.concat(frames, ignore_index=True)
        n_states = acts.shape[1]
        df["depth"] = 100 * df.layer / (n_states - 1)
        io.write_parquet(df, run.path("h2_metrics.parquet"))

        apply_style()
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
        for col, position in enumerate(("query_item", "decision")):
            sub = df[df.position == position]
            g = sub.groupby("depth")
            for row, (metric_c, metric_u, ylabel) in enumerate((
                    ("delta_snr_cued", "delta_snr_uncued", "ΔSNR vs random-label control"),
                    ("delta_acc_cued", "delta_acc_uncued", "Δ decoding accuracy vs control"))):
                ax = axes[row, col]
                for color, metric, label in ((SERIES[0], metric_c, "cued"),
                                             (SERIES[1], metric_u, "uncued")):
                    mean = g[metric].mean()
                    lo, hi = g[metric].quantile(0.25), g[metric].quantile(0.75)
                    ax.plot(mean.index, mean.values, color=color, label=f"{label} attribute")
                    ax.fill_between(mean.index, lo.values, hi.values, color=color, alpha=0.15,
                                    lw=0)
                ax.axhline(0, color=INK_MUTED, lw=1)
                ax.set(ylabel=ylabel, title=f"{position}")
                if row == 1:
                    ax.set_xlabel("Normalized depth (0 = embeddings)")
                ax.legend(fontsize=7)
        fig.suptitle("Exp 2 (H2): in-context vs random-label control; line = mean over "
                     "domain × cue × m, band = IQR", x=0.01, ha="left")
        fig.tight_layout()
        save(fig, run.path("h2_profile.png"))

        summ = (df.groupby(["position", "layer"])[
            ["delta_snr_cued", "delta_snr_uncued", "delta_acc_cued", "delta_acc_uncued",
             "acc_cued_main", "acc_uncued_main", "acc_cued_ctrl", "acc_uncued_ctrl"]]
            .mean().round(3))
        lines = [f"# Experiment 2, H2: {cfg.model}", "",
                 f"Source run `{args.run}`; grouped by {', '.join(group_cols)}.", "",
                 "![H2 profile](h2_profile.png)", ""]
        if len(wstats):
            lines += [
                "## Layer windows (D-021)", "",
                "`h2_delta_snr_cued`: ΔSNR_cued vs the random-label control, mean over the "
                "window's layers and over groups. `h2_selectivity`: ΔSNR_cued - ΔSNR_uncued. "
                "`jack_ci_*`: jackknife 95% CI over query items, the reported interval (T-036; "
                "conservative); `jack90_ci_*`: the 90% version, which must sit inside +/- delta "
                "for P4. `ci_*`: item-bootstrap percentile CI, biased upward for these "
                f"statistics, for comparison ({args.n_boot} draws). `tost_p`: equivalence of "
                "the query-item ΔSNR_cued within +/- delta (D-023 P4). `perm_p`: one-sided, "
                + ("each main prompt and its random-label twin swap labels with probability 1/2"
                   if args.null == "twin" else
                   "main / random-label labels shuffled within groups")
                + f" ({args.n_perm} draws, at {args.perm_positions}); `null_95` is the null's "
                "95th percentile. The windows were fixed from the 2B-Base val run, so on val "
                "these numbers are exploratory.", "",
                wstats.round(4).to_markdown(index=False), ""]
        lines += ["## Mean over groups", "", summ.to_markdown(), ""]
        for dom, g in df.groupby("domain"):
            lines += [f"## {dom}", "", g.groupby(["position", "cued_attr", "layer"])[
                ["delta_snr_cued", "delta_snr_uncued", "delta_acc_cued", "delta_acc_uncued"]]
                .mean().round(3).to_markdown(), ""]
        run.path("H2_REPORT.md").write_text("\n".join(lines))
        print(summ.to_string(), "\nrun dir:", run.dir)


if __name__ == "__main__":
    main()
