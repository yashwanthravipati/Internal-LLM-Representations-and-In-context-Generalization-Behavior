"""Holm-Bonferroni and the D-023 family runner."""

import importlib.util
import json
import sys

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


def _write(d, summary=None, extra=None, prompt_set="-"):
    import yaml

    d.mkdir(parents=True, exist_ok=True)
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    cfg = {"exp": "x", "model": "m", "prompt_set": prompt_set, "extra": extra or {}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    return str(d)


def frozen_inputs(tmp_path):
    """Fake runs that pass every check of run_confirmatory.py."""
    def prompts(split):
        f = tmp_path / f"{split}.jsonl"
        io.write_jsonl([{"split": split}], f)
        return str(f)

    val_run = _write(tmp_path / "exp2val", extra={}, prompt_set=prompts("val"))
    test_run = _write(tmp_path / "exp2test", extra={}, prompt_set=prompts("test"))
    p1 = _write(tmp_path / "p1", {"rho": 0.3, "ci95": [0.2, 0.4], "perm_p": 0.001,
                                  "exploratory": False, "null": "category relabelling"},
                {"select_split": "val", "eval_split": "test"})
    p2 = _write(tmp_path / "p2", {"split": "test", "pattern_effect": {
        "difference": 0.5, "p_one_sided": 0.0001, "ci95": [0.4, 0.6]}})
    h2 = _write(tmp_path / "h2", extra={"source_run": test_run, "equivalence_delta": 0.0085,
                                        "groups_from": val_run})
    pd.DataFrame([
        {"position": "decision", "layers": "15-19", "claim": "h2_selectivity",
         "estimate": 0.016, "jack_ci_low": 0.005, "jack_ci_high": 0.03, "jack90_ci_low": 0.007,
         "jack90_ci_high": 0.028, "perm_p": 0.01, "tost_p": np.nan, "null": "twin",
         "n_perm": 2000},
        {"position": "query_item", "layers": "5-14", "claim": "h2_delta_snr_cued",
         "estimate": 0.0, "jack_ci_low": -0.002, "jack_ci_high": 0.002, "jack90_ci_low": -0.0017,
         "jack90_ci_high": 0.0017, "perm_p": np.nan, "tost_p": 0.001, "null": "none",
         "n_perm": 0},
    ]).to_csv(f"{h2}/h2_windows.csv", index=False)
    p5 = _write(tmp_path / "p5", {"cross_fit": True, "val_run": val_run, "test_run": test_run,
                                  "incremental_shift": {"gain": 0.02, "ci_low": -0.01,
                                                        "ci_high": 0.05, "p_le_0": 0.12,
                                                        "n_boot": 2000}})
    p6 = _write(tmp_path / "p6", {"exploratory": False, "fit_split": "val", "split": "test",
                                  "converged": {"theory + order": True, "order": True},
                                  "loglik_gain_theory_over_order": {
                                      "gain": 0.01, "ci95": [0.005, 0.015], "p_le_0": 0.0005,
                                      "n_boot": 2000}})
    return {"--p1": p1, "--p2": p2, "--h2": h2, "--p5": p5, "--p6": p6}


def run_runner(tmp_path, monkeypatch, argv):
    root = tmp_path / "results"
    root.mkdir(exist_ok=True)

    class Run(RUN):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    spec = importlib.util.spec_from_file_location(
        "run_confirmatory", io.REPO_ROOT / "scripts" / "run_confirmatory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    before = set(root.iterdir())
    mod.main()
    (out,) = list(set(root.iterdir()) - before)
    return out


def test_runner_reads_every_primary_test(tmp_path, monkeypatch):
    args = frozen_inputs(tmp_path)
    out = run_runner(tmp_path, monkeypatch, [x for kv in args.items() for x in kv])
    fam = pd.read_csv(out / "family.csv").set_index("test")
    assert list(fam.index) == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert fam.loc["P5", "reject_h0"] == False  # noqa: E712  (0.12 * 2 > 0.05)
    assert fam.loc["P1", "reject_h0"] and fam.loc["P4", "reject_h0"]
    assert np.isclose(fam.loc["P3", "p_holm"], 0.02)  # 0.01 is 5th smallest of 6 -> x2
    assert fam.loc["P4", "ci_level"] == 0.9 and np.isclose(fam.loc["P4", "ci_high"], 0.0017)
    assert fam.loc["P2", "ci_low"] == 0.4
    assert json.loads((out / "summary.json").read_text())["confirmatory"]


def test_runner_counts_a_missing_test_as_p_one(tmp_path, monkeypatch):
    args = frozen_inputs(tmp_path)
    args.pop("--p6")
    out = run_runner(tmp_path, monkeypatch, [x for kv in args.items() for x in kv])
    fam = pd.read_csv(out / "family.csv").set_index("test")
    assert len(fam) == 6 and fam.loc["P6", "p"] == 1 and fam.loc["P6", "source"] == "MISSING"
    assert np.isclose(fam.loc["P2", "p_holm"], 0.0006)  # smallest p, still x6


def test_runner_refuses_exploratory_or_val_inputs(tmp_path, monkeypatch):
    import pytest

    args = frozen_inputs(tmp_path)
    _write(tmp_path / "p1", {"rho": 0.3, "ci95": [0.2, 0.4], "perm_p": 0.001,
                             "exploratory": True, "null": "category relabelling"},
           {"select_split": "val", "eval_split": "val"})
    with pytest.raises(SystemExit, match="P1"):
        run_runner(tmp_path, monkeypatch, [x for kv in args.items() for x in kv])
    out = run_runner(tmp_path, monkeypatch,
                     [x for kv in args.items() for x in kv] + ["--dry-run"])
    assert "NOT CONFIRMATORY" in (out / "CONFIRMATORY.md").read_text()
