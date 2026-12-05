"""D-030: the patching family runner on synthetic runs with known effects."""

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import yaml

from icl_geometry import io
from icl_geometry.analysis.causal import bootstrap_p, equivalence

RUN = io.Run

SPEC = {
    "frozen": True, "model": "m", "alpha": 0.05, "min_boot": 500,
    "exp1": {"prompt_set": "data/prompts/p1.jsonl", "prompt_set_hash": "h1",
             "windows": "query_item:5-14",
             "C1": {"condition": "decision state 17", "threshold": 0.5},
             "C2": {"condition": "query_item window 5-14", "margin": 0.2}},
    "exp2": {"prompt_set": "data/prompts/p2.jsonl", "prompt_set_hash": "h2",
             "query_window": "5-14", "decision_window": "15-19",
             "C3": {"a": "decision <- other cue", "b": "decision <- shuffled"},
             "C4": {"a": "item <- other cue", "b": "item <- shuffled", "margin": 0.05}},
}


def rows(cond, n, rng, p_correct, p_base=0.25, p_source=0.65, n_items=60):
    return pd.DataFrame({"condition": cond, "target_id": [f"t{i}" for i in range(n)],
                         "query_item": [f"i{i % n_items}" for i in range(n)],
                         "correct": rng.random(n) < p_correct,
                         "baseline_correct": rng.random(n) < p_base,
                         "source_correct": rng.random(n) < p_source})


def write_run(d, design, extra, res, dirty=False):
    d.mkdir(parents=True)
    cfg = {"exp": "patching", "model": "m", "prompt_set": extra.pop("prompt_set"),
           "extra": {"design": design, **extra}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "metadata.json").write_text(json.dumps({"git": {"commit": "c0ffee", "dirty": dirty},
                                                 "status": "ok"}))
    res.to_parquet(d / "patched.parquet")
    return str(d)


def write_prompts(tmp_path) -> dict:
    """Prompt files for the synthetic runs: each Exp 1 target has its own demos; Exp 2 targets
    share 50 demo contexts. Returns the spec with their paths and hashes."""
    p1 = [{"prompt_id": f"t{i}", "text": f"demo set {i}\nq{i} ->"} for i in range(1500)]
    p2 = [{"prompt_id": f"t{i}", "text": f"demo set {i % 50}\nq{i} ->"} for i in range(1000)]
    spec = json.loads(json.dumps(SPEC))
    for part, recs, name in (("exp1", p1, "p1.jsonl"), ("exp2", p2, "p2.jsonl")):
        path = tmp_path / name
        io.write_jsonl(recs, path)
        spec[part] |= {"prompt_set": str(path), "prompt_set_hash": io.prompt_set_hash(recs)}
    return spec


def make_runs(tmp_path, c2_effect=0.25, c4_effect=0.6, **overrides):
    spec = write_prompts(tmp_path)
    rng = np.random.default_rng(0)
    r1 = pd.concat([rows("decision state 17", 1500, rng, 0.62),
                    rows("query_item window 5-14", 1500, rng, c2_effect)])
    r2 = pd.concat([rows("decision <- other cue", 1000, rng, 0.45, 0.6),
                    rows("decision <- shuffled", 1000, rng, 0.56, 0.6),
                    rows("item <- other cue", 1000, rng, c4_effect, 0.6),
                    rows("item <- shuffled", 1000, rng, 0.6, 0.6)])
    e1 = {"prompt_set": spec["exp1"]["prompt_set"],
          "prompt_set_hash": spec["exp1"]["prompt_set_hash"], "splits": ["test"],
          "limit": None, "exp1_windows": "query_item:5-14"} | overrides.get("exp1", {})
    e2 = {"prompt_set": spec["exp2"]["prompt_set"],
          "prompt_set_hash": spec["exp2"]["prompt_set_hash"], "splits": ["test"],
          "limit": None, "query_window": "5-14", "decision_window": "15-19"} | \
        overrides.get("exp2", {})
    return (write_run(tmp_path / "exp1", "exp1-order", e1, r1, overrides.get("dirty", False)),
            write_run(tmp_path / "exp2", "exp2", e2, r2), spec)


def run_runner(tmp_path, monkeypatch, exp1, exp2, spec):
    root = tmp_path / "results"
    root.mkdir(exist_ok=True)

    class Run(RUN):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    monkeypatch.syspath_prepend(str(io.REPO_ROOT / "scripts"))
    s = importlib.util.spec_from_file_location(
        "run_patching_confirmatory", io.REPO_ROOT / "scripts" / "run_patching_confirmatory.py")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    monkeypatch.setattr(mod, "frozen_spec", lambda commits, path=None: (spec, []))
    monkeypatch.setattr(sys, "argv", ["x", "--exp1", exp1, "--exp2", exp2])
    before = set(root.iterdir())
    mod.main()
    (out,) = list(set(root.iterdir()) - before)
    return json.loads((out / "summary.json").read_text())


def test_bootstrap_p_and_equivalence():
    d = np.linspace(0.6, 1.0, 101)
    assert bootstrap_p(d, 0.5) == 1 / 102
    assert bootstrap_p(d, 0.5, greater=False) == 1.0
    eq = equivalence(np.linspace(-0.01, 0.01, 101), 0.05)
    assert eq["p"] < 0.05 and -0.01 <= eq["ci90"][0] < eq["ci90"][1] <= 0.01
    assert equivalence(np.linspace(0.0, 0.1, 101), 0.05)["p"] > 0.05


def test_family_confirms_planted_effects(tmp_path, monkeypatch):
    out = run_runner(tmp_path, monkeypatch, *make_runs(tmp_path))
    assert out["confirmatory"], out["problems"]
    fam = {r["test"]: r for r in out["family"]}
    assert all(fam[t]["reject_h0"] for t in ("C1", "C2", "C3", "C4"))
    assert fam["C1"]["estimate"] > 0.5 and abs(fam["C2"]["estimate"]) < 0.2
    assert fam["C3"]["estimate"] < 0 and fam["C2"]["ci_level"] == 0.9


def test_exp2_resamples_demo_contexts_when_frozen_so(tmp_path, monkeypatch):
    exp1, exp2, spec = make_runs(tmp_path)
    spec["exp2"]["bootstrap_unit"] = "demo_context"
    out = run_runner(tmp_path, monkeypatch, exp1, exp2, spec)
    fam = {r["test"]: r for r in out["family"]}
    assert fam["C3"]["unit"] == "demo_context" and fam["C3"]["n_contexts"] == 50
    assert fam["C1"]["unit"] == "query_item"


def test_non_finite_results_are_refused(tmp_path, monkeypatch):
    """Source and target accuracies that tie make recovery undefined: refuse, don't test."""
    exp1, exp2, spec = make_runs(tmp_path)
    res = pd.read_parquet(f"{exp1}/patched.parquet")
    res["source_correct"] = res["baseline_correct"]
    res.to_parquet(f"{exp1}/patched.parquet")
    out = run_runner(tmp_path, monkeypatch, exp1, exp2, spec)
    assert not out["confirmatory"]
    assert any("non-finite" in p or "finite" in p for p in out["problems"])


def test_a_prompt_file_that_changed_since_the_freeze_is_refused(tmp_path, monkeypatch):
    exp1, exp2, spec = make_runs(tmp_path)
    spec["exp2"]["prompt_set_hash"] = "000000000000"
    out = run_runner(tmp_path, monkeypatch, exp1, exp2, spec)
    assert any("does not match its frozen hash" in p for p in out["problems"])


def test_family_does_not_confirm_a_large_item_effect(tmp_path, monkeypatch):
    out = run_runner(tmp_path, monkeypatch,
                     *make_runs(tmp_path, c2_effect=0.5, c4_effect=0.4))
    fam = {r["test"]: r for r in out["family"]}
    assert not fam["C2"]["reject_h0"] and not fam["C4"]["reject_h0"]
    assert fam["C1"]["reject_h0"]


def test_runner_refuses_runs_that_do_not_match_the_frozen_choices(tmp_path, monkeypatch):
    *runs, spec = make_runs(tmp_path, exp1={"prompt_set_hash": "other", "limit": 500,
                                            "exp1_windows": None},
                            exp2={"splits": ["val"], "decision_window": "16-20"}, dirty=True)
    out = run_runner(tmp_path, monkeypatch, *runs, spec)
    assert not out["confirmatory"]
    text = " ".join(out["problems"])
    for needle in ("prompt set hash", "--limit", "--exp1-windows", "splits", "decision_window",
                   "clean tree"):
        assert needle in text, needle


def test_a_missing_condition_counts_as_p_one(tmp_path, monkeypatch):
    exp1, exp2, spec = make_runs(tmp_path)
    spec["exp1"]["C1"]["condition"] = "decision state 18"
    out = run_runner(tmp_path, monkeypatch, exp1, exp2, spec)
    fam = {r["test"]: r for r in out["family"]}
    assert fam["C1"]["p_holm"] == 1 and not fam["C1"]["reject_h0"]
    assert any("missing" in p for p in out["problems"])


def test_patching_runner_refuses_a_full_test_run_before_the_freeze(tmp_path, monkeypatch):
    """A full run on test prompts is the D-030 test: with the frozen file unfrozen (or the tree
    dirty, or another prompt hash) the runner stops before loading any model."""
    monkeypatch.syspath_prepend(str(io.REPO_ROOT / "scripts"))
    s = importlib.util.spec_from_file_location("run_patching",
                                               io.REPO_ROOT / "scripts" / "run_patching.py")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    path = tmp_path / "test_prompts.jsonl"
    io.write_jsonl([{"prompt_id": "x", "split": "test"}], path)
    monkeypatch.setattr(mod, "load_model", lambda name: (_ for _ in ()).throw(
        AssertionError("the model must not be loaded")))
    monkeypatch.setattr(sys, "argv", ["x", "--design", "exp2", "--model", "m",
                                      "--prompt-set", str(path)])
    try:
        mod.main()
    except SystemExit as e:
        assert "refusing a full test-split patching run" in str(e)
    else:
        raise AssertionError("no refusal")
