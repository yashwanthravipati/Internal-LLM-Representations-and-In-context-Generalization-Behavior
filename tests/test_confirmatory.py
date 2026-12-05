"""Holm-Bonferroni and the D-023 family runner."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.analysis.confirmatory import holm

RUN = io.Run  # the unpatched class (run_runner may patch io.Run more than once per test)


def test_holm_known_answers():
    adj, rej = holm([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.03, 0.06, 0.06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert list(rej) == [True, False, False, True]
    adj, rej = holm([0.2, np.nan, 0.001])  # NaN counts as p = 1: the family stays at 3
    assert adj[1] == 1 and not rej[1] and np.isclose(adj[2], 0.003)
    _, rej = holm([0.025, 0.5])
    assert rej[0]  # adjusted 0.05 <= alpha


COMMIT = "c0ffee"


def _write(d, summary=None, extra=None, prompt_set="-", model="m", dirty=False):
    import yaml

    d.mkdir(parents=True, exist_ok=True)
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    cfg = {"exp": "x", "model": model, "prompt_set": prompt_set, "extra": extra or {}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "metadata.json").write_text(json.dumps({"git": {"commit": COMMIT, "dirty": dirty}}))
    return str(d)


def frozen_inputs(tmp_path):
    """Fake runs that pass every check of run_confirmatory.py, and the frozen spec they match.
    Returns (argv dict, spec)."""
    import yaml

    def prompts(split):
        f = tmp_path / f"{split}.jsonl"
        io.write_jsonl([{"split": split}], f)
        return str(f)

    spec = yaml.safe_load((io.REPO_ROOT / "configs" / "confirmatory.yaml").read_text())
    v1 = _write(tmp_path / "exp1val", prompt_set=prompts("val"))
    t1 = _write(tmp_path / "exp1test", prompt_set=prompts("test"))
    v2 = _write(tmp_path / "exp2val", prompt_set=prompts("val"))
    t2 = _write(tmp_path / "exp2test", prompt_set=prompts("test"))
    model = spec["model"]
    spec |= {"frozen": True, "val_runs": {"exp1": v1, "exp2": v2}}
    spec["p1"]["layer"] = 9
    spec["h2"]["delta"] = 0.0085
    spec["p6"] |= {"method": "B", "representation": "full", "layer": 9}
    p1 = _write(tmp_path / "p1", {"rho": 0.3, "ci95": [0.2, 0.4], "perm_p": 0.001,
                                  "exploratory": False, "null": "category relabelling",
                                  "selected_layer": 9, "n_perm": 1000},
                {"select_split": "val", "eval_split": "test", "behavior": [v1, t1],
                 "error": "soft_error", "calib_error": "error", "geometry_items": "all",
                 "knowledge": spec["knowledge"], "n_perm": 1000}, model=model)
    p2 = _write(tmp_path / "p2", {"split": "test", "pattern_effect": {
        "m": 2, "difference": 0.5, "p_one_sided": 0.0001, "ci95": [0.4, 0.6], "n_perm": 10000,
        "n_boot": 2000}}, {"behavior": [t1], "n_perm": 10000, "n_boot": 2000}, model=model)
    h2 = _write(tmp_path / "h2", extra={"source_run": t2, "equivalence_delta": 0.0085,
                                        "groups_from": v2, "n_perm": 2000}, model=model)
    pd.DataFrame([
        {"position": "decision", "layers": "15-19", "claim": "h2_selectivity",
         "estimate": 0.016, "jack_ci_low": 0.005, "jack_ci_high": 0.03, "jack90_ci_low": 0.007,
         "jack90_ci_high": 0.028, "perm_p": 0.01, "tost_p": np.nan, "null": "twin",
         "n_perm": 2000, "n_unpaired": 0},
        {"position": "query_item", "layers": "5-14", "claim": "h2_delta_snr_cued",
         "estimate": 0.0, "jack_ci_low": -0.002, "jack_ci_high": 0.002, "jack90_ci_low": -0.0017,
         "jack90_ci_high": 0.0017, "perm_p": np.nan, "tost_p": 0.001, "null": "none",
         "n_perm": 0, "n_unpaired": 0},
    ]).to_csv(f"{h2}/h2_windows.csv", index=False)
    p5 = _write(tmp_path / "p5", {"cross_fit": True, "val_run": v2, "test_run": t2,
                                  "incremental_shift": {"gain": 0.02, "ci_low": -0.01,
                                                        "ci_high": 0.05, "p_le_0": 0.12,
                                                        "n_boot": 2000},
                                  "incremental_shift_baseline": ["label_bias", "m", "snr"]},
                {"n_boot": 2000}, model=model)
    p6 = _write(tmp_path / "p6", {"exploratory": False, "fit_split": "val", "split": "test",
                                  "representation": "full", "layer": 9, "theory_run": p1,
                                  "fit_theory_run": p1,
                                  "converged": {"theory + order": True, "order": True},
                                  "loglik_gain_theory_over_order": {
                                      "gain": 0.01, "ci95": [0.005, 0.015], "p_le_0": 0.0005,
                                      "n_boot": 2000}},
                {"behavior": [t1], "fit_behavior": [v1], "n_boot": 2000}, model=model)
    return {"--p1": p1, "--p2": p2, "--h2": h2, "--p5": p5, "--p6": p6}, spec


def run_runner(tmp_path, monkeypatch, argv, spec=None):
    """Runs the runner; `spec` stands in for the frozen file at the runs' commit."""
    root = tmp_path / "results"
    root.mkdir(exist_ok=True)

    class Run(RUN):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    spec_ = importlib.util.spec_from_file_location(
        "run_confirmatory", io.REPO_ROOT / "scripts" / "run_confirmatory.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    if spec is not None:
        monkeypatch.setattr(mod, "frozen_spec", lambda commits: (spec, []))
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    before = set(root.iterdir())
    mod.main()
    (out,) = list(set(root.iterdir()) - before)
    return out


def argv(args):
    return [x for kv in args.items() for x in kv]


def test_runner_reads_every_primary_test(tmp_path, monkeypatch):
    args, spec = frozen_inputs(tmp_path)
    out = run_runner(tmp_path, monkeypatch, argv(args), spec)
    fam = pd.read_csv(out / "family.csv").set_index("test")
    assert list(fam.index) == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert fam.loc["P5", "reject_h0"] == False  # noqa: E712  (0.12 * 2 > 0.05)
    assert fam.loc["P1", "reject_h0"] and fam.loc["P4", "reject_h0"]
    assert np.isclose(fam.loc["P3", "p_holm"], 0.02)  # 0.01 is 5th smallest of 6 -> x2
    assert fam.loc["P4", "ci_level"] == 0.9 and np.isclose(fam.loc["P4", "ci_high"], 0.0017)
    assert fam.loc["P2", "ci_low"] == 0.4
    summ = json.loads((out / "summary.json").read_text())
    assert summ["confirmatory"] and summ["problems"] == []
    assert len(summ["test_runs"]) == 7  # five analyses + the two test behavior runs


def test_runner_counts_a_missing_test_as_p_one(tmp_path, monkeypatch):
    args, spec = frozen_inputs(tmp_path)
    args.pop("--p6")
    out = run_runner(tmp_path, monkeypatch, argv(args), spec)
    fam = pd.read_csv(out / "family.csv").set_index("test")
    assert len(fam) == 6 and fam.loc["P6", "p"] == 1 and fam.loc["P6", "source"] == "MISSING"
    assert np.isclose(fam.loc["P2", "p_holm"], 0.0006)  # smallest p, still x6


def test_runner_refuses_exploratory_or_val_inputs(tmp_path, monkeypatch):
    import pytest

    args, spec = frozen_inputs(tmp_path)
    s = json.loads((tmp_path / "p1" / "summary.json").read_text())
    (tmp_path / "p1" / "summary.json").write_text(json.dumps(s | {"exploratory": True}))
    with pytest.raises(SystemExit, match="P1"):
        run_runner(tmp_path, monkeypatch, argv(args), spec)
    out = run_runner(tmp_path, monkeypatch, argv(args) + ["--dry-run"], spec)
    assert "NOT CONFIRMATORY" in (out / "CONFIRMATORY.md").read_text()


def test_runner_refuses_anything_off_the_frozen_choices(tmp_path, monkeypatch):
    """Second review: a different layer, error measure, delta, P6 method or val run, a dirty
    run, a missing decision row, an unpaired twin or a NaN interval must all be refused."""
    import pytest

    def refused(edit, match):
        args, spec = frozen_inputs(tmp_path / match.replace(" ", "_"))
        edit(args, spec)
        with pytest.raises(SystemExit, match=match):
            run_runner(tmp_path / match.replace(" ", "_"), monkeypatch, argv(args), spec)

    refused(lambda a, s: s["p1"].update(layer=10), "P1: layer")
    refused(lambda a, s: s["p1"].update(error="error"), "P1: error")
    refused(lambda a, s: s["h2"].update(delta=0.02), "P4: delta")
    refused(lambda a, s: s["p6"].update(method="A"), "P6: a method B run")
    refused(lambda a, s: s["val_runs"].update(exp2=a["--p1"]), "P5: not the frozen val run")

    def dirty(a, s):
        m = Path(a["--p2"]) / "metadata.json"
        m.write_text(json.dumps({"git": {"commit": COMMIT, "dirty": True}}))
    refused(dirty, "not run from a clean tree")

    def drop_decision(a, s):
        f = Path(a["--h2"]) / "h2_windows.csv"
        w = pd.read_csv(f)
        w[w.position != "decision"].to_csv(f, index=False)
    refused(drop_decision, "lacks the decision")

    def unpaired(a, s):
        f = Path(a["--h2"]) / "h2_windows.csv"
        pd.read_csv(f).assign(n_unpaired=3).to_csv(f, index=False)
    refused(unpaired, "without a twin")

    def nan_ci(a, s):
        f = Path(a["--p5"]) / "summary.json"
        d = json.loads(f.read_text())
        d["incremental_shift"]["ci_low"] = float("nan")
        f.write_text(json.dumps(d))
    refused(nan_ci, "non-finite")

    def other_theory(a, s):  # P6-B's SNR from a run other than the checked P1 run
        f = Path(a["--p6"]) / "summary.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | {"theory_run": a["--p2"],
                                                              "fit_theory_run": a["--p2"]}))
    refused(other_theory, "is not the P1 run")

    def few_requested(a, s):  # requested below the frozen minimum
        f = Path(a["--h2"]) / "config.yaml"
        f.write_text(f.read_text().replace("n_perm: 2000", "n_perm: 500"))
    refused(few_requested, "500 permutations requested")

    def many_nan(a, s):  # more than 1% of the requested draws non-finite
        f = Path(a["--p5"]) / "summary.json"
        d = json.loads(f.read_text())
        d["incremental_shift"]["n_boot"] = 1900
        f.write_text(json.dumps(d))
    refused(many_nan, "only 1900 of 2000")


def test_runner_accepts_a_few_nan_draws(tmp_path, monkeypatch):
    """The minimum applies to the draws requested: a NaN draw at the default count (2000
    requested, 1999 finite) must not refuse a valid test (follow-up review)."""
    args, spec = frozen_inputs(tmp_path)
    f = Path(args["--p5"]) / "summary.json"
    d = json.loads(f.read_text())
    d["incremental_shift"]["n_boot"] = 1999
    f.write_text(json.dumps(d))
    out = run_runner(tmp_path, monkeypatch, argv(args), spec)
    assert json.loads((out / "summary.json").read_text())["confirmatory"]


def test_frozen_file_is_complete_once_frozen():
    """Before the freeze the committed file must not pass as frozen; once frozen (2026-11-30)
    every choice the runner checks must be filled in, with the D-021 windows."""
    import yaml

    spec = yaml.safe_load((io.REPO_ROOT / "configs" / "confirmatory.yaml").read_text())
    assert spec["h2"]["windows"] == {"query_item": "5-14", "decision": "15-19"}
    if not spec["frozen"]:
        return
    assert all(spec["val_runs"].values()) and spec["model"] and spec["knowledge"]
    assert isinstance(spec["p1"]["layer"], int) and 0 < spec["h2"]["delta"] < 0.05
    p6 = spec["p6"]
    assert p6["method"] in ("A", "B") and p6["representation"] and isinstance(p6["layer"], int)
    assert (p6["select_from"] is not None) == (p6["method"] == "A")
    for run in spec["val_runs"].values():  # the val runs it names exist locally
        assert (io.REPO_ROOT / run / "config.yaml").exists()


def test_frozen_spec_is_read_from_the_runs_commits(tmp_path, monkeypatch):
    """The frozen file comes from git at the recorded commits, not from the working tree."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    spec_ = importlib.util.spec_from_file_location(
        "run_confirmatory", io.REPO_ROOT / "scripts" / "run_confirmatory.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    f = tmp_path / "configs" / "confirmatory.yaml"
    git("init", "-q")
    f.write_text("frozen: false\n")
    git("add", ".")
    git("commit", "-q", "-m", "template")
    c0 = git("rev-parse", "HEAD").strip()
    f.write_text("frozen: true\np1: {layer: 9}\n")
    git("commit", "-q", "-am", "freeze")
    c1 = git("rev-parse", "HEAD").strip()
    f.write_text("frozen: true\np1: {layer: 3}\n")  # edited after the runs, not committed
    spec, problems = mod.frozen_spec([c1, c1])
    assert problems == [] and spec["p1"]["layer"] == 9
    _, problems = mod.frozen_spec([c0])
    assert any("not frozen" in p for p in problems)
    _, problems = mod.frozen_spec([c0, c1])
    assert any("different versions" in p for p in problems)


def test_runner_cross_checks_the_runs_behind_the_tests(tmp_path, monkeypatch):
    """P2 and P6 read P1's test behavior; P5 reads the H2 source run; P5 has no --layer
    override (2026-12-02 review)."""
    import yaml

    a, spec = frozen_inputs(tmp_path)
    other = _write(tmp_path / "exp1test_copy", prompt_set=str(tmp_path / "test.jsonl"))
    for key, change in (("--p2", {"behavior": [other]}), ("--p5", {"layer": 7})):
        f = Path(a[key]) / "config.yaml"
        cfg = yaml.safe_load(f.read_text())
        cfg["extra"] |= change
        f.write_text(yaml.safe_dump(cfg))
    out = run_runner(tmp_path, monkeypatch, argv(a) + ["--dry-run"], spec)
    text = " ".join(json.loads((out / "summary.json").read_text())["problems"])
    assert "P2: test behavior" in text and "--layer override" in text
