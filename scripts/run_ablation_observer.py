"""D-040: what the habit-carrier ablation does to the observer's two signals, the observer's
frozen prediction of it, and the one-time test evaluation (EXPLORATORY; no model is run).

    # 1. val: the observer regression on the selection half, the ratios, the prediction for the
    #    test prompts; --freeze writes configs/ablation_frozen.yaml (commit it before step 2)
    uv run python scripts/run_ablation_observer.py --mode val --select results/<select run> \
        --behavior results/<val behavior> --predict-prompts data/prompts/exp1_main_test.jsonl \
        [--freeze]
    # 2. test, once (refuses unless the frozen file is committed and the tree clean)
    uv run python scripts/run_ablation_observer.py --mode test --test-run results/<test run> \
        --behavior results/<test behavior> --theory results/<Exp 1 analysis run>

The regression is D-038's, on the model's margin instead of a lens readout: per condition,
margin = c_label + beta_Q Q + beta_E E over the m = 2 prompts, with Q the frozen observer's
sequence prior (its sequence part) and E its evidence, both signed toward the correct label and
computed outside the model, and category-bootstrap intervals (lens_profile). The ablation's
effect on each signal is the ratio of its weight, ablated over unablated (rho_Q, rho_E).

Prediction (val, frozen): the D-037 observer (logit P(correct)) with its m = 2 prior weights
(transitions and label identity) times rho_Q and its m = 2 evidence weight times rho_E; the
predicted accuracy change is the mean change in P(correct) over the test m = 2 prompts.

Test criteria (DECISIONS D-040): A1-A3 from the test run (ablation minus the matched sets), B1
(rho_Q interval below 1, rho_E interval lower bound >= 0.8), B2 (the frozen predicted accuracy
change inside the interval of the observed change from unablated). Secondary: the gap to Eq. 1's
error and Spearman rho of task soft error with Eq. 1 error, unablated vs ablated (category
bootstrap of the difference). Exploratory: the removed signal (unablated minus ablated margin)
against the observer's prior, and Dynamic Belief Model persistences fitted to it (D-039 part C).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import run_exp1_dbm_params as dbm
import run_exp1_observer as ro
import yaml
from run_exp1_lens_observer import json_safe, signals
from run_exp1_observer_v2 import committed_or_problems
from scipy.special import expit
from scipy.stats import spearmanr

from icl_geometry import io
from icl_geometry.analysis import lens_profile as lp
from icl_geometry.analysis.exp1 import category_resamples

FROZEN = "configs/ablation_frozen.yaml"
MODEL = "Qwen/Qwen3.5-2B-Base"
# positions of the m = 2 weights in the D-037 Bayesian observer's parameter vector
# (run_exp1_observer.BAYES_NAMES)
W_TRANS_M2, W_LABEL_M2, W_EVIDENCE_M2 = 0, 2, 4


def observer_spec() -> dict:
    frozen, _ = ro.frozen_spec_or_exit(dry_run=True)
    if MODEL not in frozen["models"]:
        raise SystemExit(f"no frozen observer spec for {MODEL}")
    return frozen["models"][MODEL]


def with_signals(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    ev = ro.Evidence(MODEL, spec["knowledge"], [df])
    df = df.copy()
    df["proto"] = ev.proto(df, spec["layer"])
    df["llr"] = ev.llr(df, spec["layer"], spec["lam"])
    df["Q"], df["E"] = signals(df, spec)
    return df


def prompts_with_margins(behavior: str, margins: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """The behavior run's records of the prompts in `margins` (by prompt_id), with the observer
    signals and the margin columns."""
    df, _ = ro.load_runs([behavior], None)
    # the behavior run's own margin columns: keep the content-free ("N/A") calibration as a
    # labelled reference (a removal of the measured prior that keeps the rest), drop the others
    df = df.rename(columns={"margin_calibrated": "ref_na_calibrated"})
    df = df.drop(columns=[c for c in df if c.startswith("margin_")])
    keep = [c for c in margins if c.startswith("margin_")] + ["prompt_id"]
    df = df.merge(margins[keep].rename(columns={"margin_ablated": "margin_abl"}),
                  on="prompt_id", how="inner", validate="one_to_one")
    if len(df) != len(margins):
        raise SystemExit(f"{len(margins) - len(df)} prompts are missing from {behavior}")
    if set(df.m) != {2}:
        raise SystemExit("the ablation runs are m = 2 only")
    return with_signals(df, spec)


def profiles(df: pd.DataFrame, cols: list[str], n_boot: int, seed: int = 0) -> tuple:
    """beta_Q, beta_E (and standardised e_Q, e_E) per margin column, estimates and category-
    bootstrap draws."""
    codes, ta, tb, cats = lp.task_codes(df.a, df.b)
    Z, nd = lp.design_matrix(df.correct_label, df.Q, df.E, df[cols].to_numpy(float))
    grams = lp.task_grams(Z, codes, len(ta))
    est = lp.profile_from_gram(grams.sum(0), nd)
    draws = lp.bootstrap_profiles(grams, lp.category_weights(ta, tb, len(cats), n_boot, seed),
                                  nd)
    return est, draws


def ratio(est: dict, draws: dict, key: str, num: int, den: int) -> dict:
    r = draws[key][:, num] / draws[key][:, den]
    r = r[np.isfinite(r)]
    return {"estimate": float(est[key][num] / est[key][den]),
            "ci_low": float(np.percentile(r, 2.5)), "ci_high": float(np.percentile(r, 97.5)),
            "n_draws": len(r)}


def profile_table(est: dict, draws: dict, cols: list[str]) -> pd.DataFrame:
    rows = []
    for j, c in enumerate(cols):
        row = {"condition": c.removeprefix("margin_")}
        for k in ("beta_Q", "beta_E", "e_Q", "e_E", "r2"):
            row[k] = float(est[k][j])
            row[f"{k}_ci_low"] = float(np.nanpercentile(draws[k][:, j], 2.5))
            row[f"{k}_ci_high"] = float(np.nanpercentile(draws[k][:, j], 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def removed_signal(df: pd.DataFrame, abl_col: str, n_boot: int) -> dict:
    """The part of the margin the ablation removed, r = unablated - ablated (toward the correct
    label): its correlation with the observer's prior Q and evidence E, and DBM persistences
    fitted to it toward the first label word (as D-039 part C)."""
    r = (df.margin_unablated - df[abl_col]).to_numpy(float)
    out = {"corr_with_Q": float(np.corrcoef(r, df.Q)[0, 1]),
           "corr_with_E": float(np.corrcoef(r, df.E)[0, 1]),
           "mean": float(r.mean()), "sd": float(r.std())}
    d = df.assign(removed_first=df.sign.to_numpy() * r)
    fit = dbm.fit_one(d, "removed_first", n_boot)
    fit.pop("R")
    out["dbm"] = json_safe(fit)
    return out


def evidence_set(select_dir, k: int, chosen: list[str]) -> list[str]:
    """The double-dissociation set (D-040): the k components with the most negative evidence
    score in the val scan among those that are not habit carriers (order push >= 0)."""
    t = pd.read_csv(select_dir / "components.csv")
    t = t[(t.order_push >= 0) & ~t.name.isin(chosen)].sort_values(["evidence", "name"])
    return t.name.head(k).tolist()


def build_extra_sets(select: str, ssum: dict, pure: str | None) -> dict[str, list[str]]:
    """The exploratory sets ablated on the test control subset (D-040), all fixed on val:
    the evidence set of size k* (the double dissociation fixed before the val run) and of size
    8; the top-k curve of the push ranking; the val matched set at k = 32 that raised accuracy
    and the six mid-layer MLPs it shared with the other k = 32 sets; the 8 strongest evidence
    suppressors of the scan; with a pure-ranking select run, all its carriers (its selected set
    is tested in a run of its own)."""
    src = io.REPO_ROOT / select
    k, chosen = ssum["selected_k"], ssum["selected_components"]
    out = {"evidence": evidence_set(src, k, chosen),
           "evidence8": evidence_set(src, 8, chosen)}
    for key, names in ssum["sets"].items():
        if key.startswith("top") and key != f"top{k}":
            out[key] = names
    out["matched32_0"] = ssum["sets"]["matched32_0"]
    out["mlp12_17"] = [f"L{i}.mlp" for i in range(12, 18)]
    # evidence suppressors: ablating them alone raised the correct-label margin most (val scan)
    t = pd.read_csv(src / "components.csv")
    out["suppress8"] = t[t.evidence > 0].sort_values(["evidence", "name"], ascending=[False, True]
                                                     ).name.head(8).tolist()
    if pure:
        ps = json.loads((io.REPO_ROOT / pure / "summary.json").read_text())
        if ps.get("ranking") != "pure" or ps.get("scan_from") != select:
            raise SystemExit(f"--pure-select {pure} is not a pure-ranking select run on the "
                             f"scan of {select}")
        out["pure_all"] = ps["ranked"]  # the selected pure set is its own test run
    return out


def predicted_change(spec: dict, prompt_path: str, rho_q: float, rho_e: float) -> dict:
    """Mean change in the D-037 observer's P(correct) over the m = 2 prompts of `prompt_path`
    when its m = 2 prior weights are scaled by rho_q and its evidence weight by rho_e."""
    p = ro.prompts_frame(prompt_path)
    p = with_signals(p[p.m == 2].reset_index(drop=True), spec)
    X = ro.design("bayesian", ro.features(p, spec))
    w = np.asarray(spec["params"]["bayesian"], float)
    w2 = w.copy()
    w2[[W_TRANS_M2, W_LABEL_M2]] *= rho_q
    w2[W_EVIDENCE_M2] *= rho_e
    p0, p1 = expit(X @ w), expit(X @ w2)
    out = {"n_prompts": len(p), "accuracy_unablated": float(p0.mean()),
           "accuracy_ablated": float(p1.mean()), "accuracy": float(p1.mean() - p0.mean())}
    for pa in ("continues", "breaks", "none"):
        k = (p.pattern_answer == pa).to_numpy()
        out[f"accuracy_{pa}"] = float(p1[k].mean() - p0[k].mean())
    out["order_effect"] = out["accuracy_continues"] - out["accuracy_breaks"]
    return out


CRITERIA = {
    "A1": "order effect, ablation - matched mean: 95% CI below 0",
    "A2": "accuracy, ablation - matched mean: 95% CI above 0",
    "A3": "accuracy on breaks prompts, ablation - matched mean: 95% CI above 0",
    "A4": "accuracy on prompts without a simple pattern, ablation - matched mean: 95% CI lower "
          "bound above -0.02 (the evidence is spared)",
    "B1": "test rho_Q 95% CI below 1 and rho_E 95% CI lower bound >= 0.8",
    "B2": "the predicted accuracy change inside the 95% CI of the observed change from "
          "unablated"}
TESTS = {
    "push": {"criteria": ["A1", "A2", "A3", "B1", "B2"],
             "status": "pre-registered before any run (D-040); k = 1 by the committed fallback "
                       "of choose_k, as no k passed the damage check"},
    "pure": {"criteria": ["A1", "A2", "A3", "A4", "B1", "B2"],
             "status": "exploratory: the ranking was designed after the val scan; the set, its "
                       "controls and these criteria were fixed on val before any test run"}}


def val_analysis(select: str, behavior: str, spec: dict, args) -> dict:
    """The observer regression on a select run's selection half: the selected set's weight
    ratios (and every condition's), the removed signal and the predicted test change."""
    src = io.REPO_ROOT / select
    io.require_val_source(select, MODEL, "--select")
    ssum = json.loads((src / "summary.json").read_text())
    if ssum.get("smoke"):
        raise SystemExit(f"{select} is a smoke run")
    k = ssum["selected_k"]
    df = prompts_with_margins(behavior, pd.read_parquet(src / "select_prompts.parquet"), spec)
    cols = ["margin_unablated", f"margin_top{k}"] + sorted(
        c for c in df if c.startswith(f"margin_matched{k}_"))
    est, draws = profiles(df, cols, args.n_boot)
    rho = {"Q": ratio(est, draws, "beta_Q", 1, 0), "E": ratio(est, draws, "beta_E", 1, 0)}
    # every set size and every matched set (exploratory): do the two weights fall together?
    allc = ["margin_unablated"] + sorted(c for c in df if c.startswith("margin_")
                                         and c != "margin_unablated") + ["ref_na_calibrated"]
    est_a, draws_a = profiles(df, allc, args.n_boot)
    curve = profile_table(est_a, draws_a, allc)
    curve["rho_Q"] = curve.beta_Q / curve.beta_Q.iloc[0]
    curve["rho_E"] = curve.beta_E / curve.beta_E.iloc[0]
    curve["accuracy"] = [float((df[c] > 0).mean()) for c in allc]
    pred = predicted_change(spec, args.predict_prompts, rho["Q"]["estimate"],
                            rho["E"]["estimate"])
    band = {f"{q}_{e}": predicted_change(spec, args.predict_prompts, rho["Q"][q], rho["E"][e])
            ["accuracy"] for q, e in (("ci_low", "ci_high"), ("ci_high", "ci_low"))}
    return {"select": select, "ssum": ssum, "k": k, "n": len(df),
            "table": profile_table(est, draws, cols), "curve": curve, "rho": rho,
            "rho_matched": {s: [float(est[f"beta_{s}"][j] / est[f"beta_{s}"][0])
                                for j in range(2, len(cols))] for s in ("Q", "E")},
            "removed": removed_signal(df, f"margin_top{k}", args.n_boot_dbm),
            "pred": pred, "band": band}


def mode_val(args) -> None:
    spec = observer_spec()
    tests = {"push": val_analysis(args.select, args.behavior, spec, args)}
    if args.pure_select:
        ps = json.loads((io.REPO_ROOT / args.pure_select / "summary.json").read_text())
        if ps.get("ranking") != "pure" or ps.get("scan_from") != args.select:
            raise SystemExit(f"--pure-select {args.pure_select} is not a pure-ranking select run "
                             f"on the scan of {args.select}")
        tests["pure"] = val_analysis(args.pure_select, args.behavior, spec, args)
    cfg = io.RunConfig(exp="ablationobserver", model=MODEL, prompt_set=args.select,
                       desc=args.desc or "val", extra=vars(args))
    with io.Run(cfg) as run:
        lines = ["# Habit-carrier ablation and the observer's signals (val, D-040)", ""]
        summary = {"exploratory": True, "split": "val", "decision": "D-040",
                   "git": io.git_state(), "tests": {}}
        for name, v in tests.items():
            v["table"].to_csv(run.path(f"profiles_{name}.csv"), index=False)
            v["curve"].to_csv(run.path(f"profiles_all_{name}.csv"), index=False)
            rho, removed, pred = v["rho"], v["removed"], v["pred"]
            summary["tests"][name] = {
                "select_run": v["select"], "k": v["k"], "n_prompts": v["n"],
                "selected_components": v["ssum"]["selected_components"], "rho": rho,
                "rho_matched": v["rho_matched"], "removed_signal": removed,
                "predicted_test_change": pred, "predicted_accuracy_change_band": v["band"]}
            lines += [f"## {name} ranking: top {v['k']} of `{v['select']}`", "",
                      f"{v['n']} selection-half prompts; components: "
                      f"{', '.join(v['ssum']['selected_components'])}.", "",
                      v["table"].round(4).to_markdown(index=False), "",
                      "Every condition (exploratory):", "",
                      v["curve"][["condition", "accuracy", "beta_Q", "beta_E", "rho_Q", "rho_E",
                                  "r2"]].round(4).to_markdown(index=False), "",
                      f"rho_Q = {rho['Q']['estimate']:.3f} [{rho['Q']['ci_low']:.3f}, "
                      f"{rho['Q']['ci_high']:.3f}]; rho_E = {rho['E']['estimate']:.3f} "
                      f"[{rho['E']['ci_low']:.3f}, {rho['E']['ci_high']:.3f}] (matched sets: "
                      f"Q {np.round(v['rho_matched']['Q'], 3).tolist()}, E "
                      f"{np.round(v['rho_matched']['E'], 3).tolist()}).", "",
                      f"Removed signal: corr with Q {removed['corr_with_Q']:.3f}, with E "
                      f"{removed['corr_with_E']:.3f}; DBM fit alpha_t "
                      f"{removed['dbm']['best']['alpha_t']}, alpha_l "
                      f"{removed['dbm']['best']['alpha_l']} (R^2 "
                      f"{removed['dbm']['best']['r2']:.3f}).", "",
                      f"Observer-predicted test accuracy change: {pred['accuracy']:+.4f} (band "
                      f"over the rho intervals {v['band']}); by pattern: continues "
                      f"{pred['accuracy_continues']:+.4f}, breaks {pred['accuracy_breaks']:+.4f}, "
                      f"none {pred['accuracy_none']:+.4f}.", ""]
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)
        if args.freeze:
            frozen = {
                "frozen": True, "decision": "D-040", "model": MODEL,
                "val_observer_run": io.rel_path(run.dir), "criteria": CRITERIA,
                "predict_prompts": args.predict_prompts,
                "predict_prompts_hash": io.prompt_set_hash(
                    io.read_jsonl(io.REPO_ROOT / args.predict_prompts)),
                "tests": {name: {
                    "select_run": v["select"], "ranking": v["ssum"].get("ranking", "push"),
                    "status": TESTS[name]["status"], "criteria": TESTS[name]["criteria"],
                    "k": v["k"], "selected_components": v["ssum"]["selected_components"],
                    "test_controls": v["ssum"]["test_controls"], "rho_Q": v["rho"]["Q"],
                    "rho_E": v["rho"]["E"], "predicted_change": v["pred"],
                    "predicted_accuracy_change_band": v["band"]} for name, v in tests.items()},
                "extra_sets": build_extra_sets(args.select, tests["push"]["ssum"],
                                               args.pure_select),
                "extra_sets_run_with": "push"}
            (io.REPO_ROOT / FROZEN).write_text(
                "# D-040: the frozen ablation sets, controls and observer predictions (written by "
                "run_ablation_observer.py --mode val --freeze).\n# Commit before the test runs "
                "and --mode test.\n" + yaml.safe_dump(json_safe(frozen), sort_keys=False))
            print(f"wrote {FROZEN}; commit it before the test runs")


def theory_rho_change(df: pd.DataFrame, theory: str, n_boot: int) -> dict:
    """Per directed task: mean soft error (unablated, ablated) against Eq. 1's error; Spearman
    rho of each and the difference, with a category-bootstrap interval."""
    th = pd.read_parquet(io.REPO_ROOT / theory / "tasks.parquet")
    layer = int(json.loads((io.REPO_ROOT / theory / "summary.json").read_text())
                ["selected_layer"])
    th = th[(th.split == df.split.iloc[0]) & (th.layer == layer) & (th.m == 2)]
    t = (df.assign(soft_un=expit(-df.margin_unablated), soft_abl=expit(-df.margin_abl))
         .groupby(["a", "b"])[["soft_un", "soft_abl"]].mean().reset_index()
         .merge(th[["a", "b", "theory_error"]], on=["a", "b"]))

    def rhos(x):
        return (spearmanr(x.theory_error, x.soft_un)[0], spearmanr(x.theory_error, x.soft_abl)[0])
    r0, r1 = rhos(t)
    d = [np.subtract(*rhos(t.iloc[i])[::-1]) for i in category_resamples(t, n_boot)]
    return {"n_tasks": len(t), "layer": layer, "rho_unablated": float(r0),
            "rho_ablated": float(r1), "difference": float(r1 - r0),
            "ci_low": float(np.nanpercentile(d, 2.5)), "ci_high": float(np.nanpercentile(d, 97.5)),
            "gap_unablated": float((t.soft_un - t.theory_error).mean()),
            "gap_ablated": float((t.soft_abl - t.theory_error).mean())}


def mode_test(args) -> None:
    problems = committed_or_problems(FROZEN)
    if problems and not args.dry_run:
        raise SystemExit("refusing the test evaluation: " + "; ".join(problems)
                         + " (--dry-run reports anyway, labelled NOT FROZEN)")
    fz = yaml.safe_load((io.REPO_ROOT / FROZEN).read_text())
    ft = fz["tests"][args.which]
    extra_sets = fz["extra_sets"] if fz.get("extra_sets_run_with") == args.which else {}
    tcfg = io.RunConfig.from_yaml(io.REPO_ROOT / args.test_run / "config.yaml")
    if tcfg.extra.get("mode") != "test" or tcfg.extra.get("limit") is not None:
        raise SystemExit(f"{args.test_run} is not a full test run")
    if tcfg.extra.get("select_from") != ft["select_run"]:
        raise SystemExit(f"the test run used another select run than the frozen {args.which} one")
    if tcfg.extra.get("selected_components") != ft["selected_components"] or \
            tcfg.extra.get("controls") != ft["test_controls"] or \
            (tcfg.extra.get("extra_sets") or {}) != extra_sets:
        raise SystemExit("the test run's components, controls or extra sets differ from the "
                         "frozen ones")
    t = io.REPO_ROOT / args.test_run
    beyond = pd.read_csv(t / "beyond_matched.csv").set_index("metric")
    changes = pd.read_csv(t / "changes.csv")
    obs = changes[(changes.condition == "ablated") & (changes.metric == "accuracy")].iloc[0]
    prm = pd.read_parquet(t / "prompts.parquet")
    spec = observer_spec()
    df = prompts_with_margins(args.behavior, prm, spec)
    cols = ["margin_unablated", "margin_abl"]
    est, draws = profiles(df, cols, args.n_boot)
    table = profile_table(est, draws, cols)
    rho = {"Q": ratio(est, draws, "beta_Q", 1, 0), "E": ratio(est, draws, "beta_E", 1, 0)}
    pred = ft["predicted_change"]["accuracy"]
    allcrit = {
        "A1": bool(beyond.ci_high["order_effect"] < 0),
        "A2": bool(beyond.ci_low["accuracy"] > 0),
        "A3": bool(beyond.ci_low["accuracy_breaks"] > 0),
        "A4": bool(beyond.ci_low["accuracy_none"] > -0.02),
        "B1": bool(rho["Q"]["ci_high"] < 1 and rho["E"]["ci_low"] >= 0.8),
        "B2": bool(obs.ci_low <= pred <= obs.ci_high)}
    crit = {k: allcrit[k] for k in ft["criteria"]}
    # every condition on the control subset (exploratory): the two weights per set
    sub = df[df.margin_matched_0.notna()].reset_index(drop=True)
    allc = (["margin_unablated", "margin_abl"]
            + sorted(c for c in sub if c.startswith("margin_matched_"))
            + [f"margin_{k}" for k in extra_sets] + ["ref_na_calibrated"])
    est_s, draws_s = profiles(sub, allc, args.n_boot)
    curve = profile_table(est_s, draws_s, allc)
    for key, j in (("rho_Q", "beta_Q"), ("rho_E", "beta_E")):
        r = draws_s[j] / draws_s[j][:, :1]
        curve[key] = curve[j] / curve[j].iloc[0]
        curve[f"{key}_ci_low"] = np.nanpercentile(r, 2.5, axis=0)
        curve[f"{key}_ci_high"] = np.nanpercentile(r, 97.5, axis=0)
    curve["accuracy"] = [float((sub[c] > 0).mean()) for c in allc]
    link = theory_rho_change(df, args.theory, args.n_boot) if args.theory else None
    # double dissociation (descriptive): each set's change from unablated on the control subset
    dis = changes[changes.condition.isin(["ablated", *extra_sets])
                  & changes.metric.isin(["order_effect", "accuracy", "accuracy_none"])]
    removed = removed_signal(df, "margin_abl", args.n_boot_dbm)
    cfg = io.RunConfig(exp="ablationobserver", model=MODEL, prompt_set=args.test_run,
                       desc=args.desc or f"test-{args.which}", extra=vars(args))
    with io.Run(cfg) as run:
        table.to_csv(run.path("profiles.csv"), index=False)
        curve.to_csv(run.path("profiles_subset.csv"), index=False)
        summary = {"exploratory": True, "decision": "D-040", "frozen": not problems,
                   "which": args.which, "status": ft["status"],
                   "problems": problems, "criteria": crit, "other_checks": {
                       k: v for k, v in allcrit.items() if k not in crit},
                   "criteria_text": {k: fz["criteria"][k] for k in allcrit},
                   "beyond_matched": beyond.reset_index().to_dict("records"),
                   "observed_accuracy_change": obs.to_dict(), "predicted_accuracy_change": pred,
                   "predicted_band": ft.get("predicted_accuracy_change_band"),
                   "rho": rho, "val_rho": {"Q": ft["rho_Q"], "E": ft["rho_E"]},
                   "theory_link": link, "removed_signal": removed, "n_prompts": len(df),
                   "dissociation": dis.to_dict("records"),
                   "git": io.git_state()}
        run.path("summary.json").write_text(json.dumps(json_safe(summary), indent=2))
        tag = "" if not problems else " **NOT FROZEN (dry run): " + "; ".join(problems) + "**"
        lines = [f"# Habit-carrier ablation, {args.which} set: test evaluation (D-040){tag}", "",
                 f"{ft['status']}.", "",
                 "Criteria: " + ", ".join(f"{k} {'met' if v else 'not met'}"
                                          for k, v in crit.items())
                 + "; other checks: " + ", ".join(f"{k} {'met' if v else 'not met'}"
                                                  for k, v in allcrit.items() if k not in crit),
                 "",
                 beyond.round(4).reset_index().to_markdown(index=False), "",
                 table.round(4).to_markdown(index=False), "",
                 f"rho_Q {rho['Q']['estimate']:.3f} [{rho['Q']['ci_low']:.3f}, "
                 f"{rho['Q']['ci_high']:.3f}], rho_E {rho['E']['estimate']:.3f} "
                 f"[{rho['E']['ci_low']:.3f}, {rho['E']['ci_high']:.3f}].", "",
                 f"Accuracy change from unablated: observed {obs.change:+.4f} [{obs.ci_low:+.4f}, "
                 f"{obs.ci_high:+.4f}]; observer-predicted (frozen) {pred:+.4f}.", ""]
        lines += ["Every condition on the control subset (exploratory; rho = weight / "
                  "unablated weight, category-bootstrap 95% CIs):", "",
                  curve[["condition", "accuracy", "rho_Q", "rho_Q_ci_low", "rho_Q_ci_high",
                         "rho_E", "rho_E_ci_low", "rho_E_ci_high"]].round(3)
                  .to_markdown(index=False), ""]
        lines += ["Changes from unablated (habit set on all prompts, extra sets on the control "
                  "subset):", "",
                  dis.round(4).to_markdown(index=False), ""]
        if link:
            lines += [f"Theory link: rho {link['rho_unablated']:.3f} -> {link['rho_ablated']:.3f} "
                      f"(difference {link['difference']:+.3f} [{link['ci_low']:+.3f}, "
                      f"{link['ci_high']:+.3f}]); gap to Eq. 1 {link['gap_unablated']:+.3f} -> "
                      f"{link['gap_ablated']:+.3f}.", ""]
        lines += [f"Removed signal: corr with Q {removed['corr_with_Q']:.3f}, with E "
                  f"{removed['corr_with_E']:.3f}; DBM alpha_t "
                  f"{removed['dbm']['best']['alpha_t']}, alpha_l "
                  f"{removed['dbm']['best']['alpha_l']} (R^2 {removed['dbm']['best']['r2']:.3f}).",
                  ""]
        run.path("REPORT.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("run dir:", run.dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["val", "test"])
    ap.add_argument("--select", default=None, help="val: the ablation select run")
    ap.add_argument("--test-run", default=None, help="test: the ablation test run")
    ap.add_argument("--which", default="push", choices=["push", "pure"],
                    help="test: which frozen test the run is")
    ap.add_argument("--behavior", required=True, help="the behavior run of the same prompts")
    ap.add_argument("--predict-prompts", default="data/prompts/exp1_main_test.jsonl")
    ap.add_argument("--theory", default=None, help="test: Exp 1 analysis run")
    ap.add_argument("--freeze", action="store_true", help=f"val: write {FROZEN}")
    ap.add_argument("--pure-select", default=None,
                    help="val --freeze: the pure-ranking select run (its sets join extra_sets)")
    ap.add_argument("--dry-run", action="store_true",
                    help="test: report even if the frozen file is not committed (NOT FROZEN)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-dbm", type=int, default=100)
    ap.add_argument("--desc", default=None)
    args = ap.parse_args()
    if args.mode == "val":
        if not args.select:
            raise SystemExit("--mode val needs --select")
        mode_val(args)
    else:
        if not args.test_run:
            raise SystemExit("--mode test needs --test-run")
        mode_test(args)


if __name__ == "__main__":
    main()
