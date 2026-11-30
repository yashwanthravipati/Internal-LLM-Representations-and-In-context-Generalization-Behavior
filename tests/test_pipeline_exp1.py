"""The Exp 1 confirmatory path end to end on the tiny model, with the new test design (two
label pairs, balanced orders): behavior on val and test -> Exp 1 analysis (select val, evaluate
test) -> prompt level and order analysis on test -> sequence theory fitted on val, evaluated
on test -> the D-023 family (P1, P2, P6). Plumbing only; the numbers mean nothing."""

import json

import numpy as np
import pandas as pd
from test_new_scripts import load_script, make_run, run_main

from icl_geometry import io
from icl_geometry.models.neutral import neutral_states
from icl_geometry.tasks.prompts import PromptConfig, exp1_items, load_domains

CATS = ["bird", "tool", "fruit", "vehicle"]


def design(split):
    return PromptConfig(name=f"main_{split}", experiment="exp1", split=split, categories=CATS,
                        m=[2, 4], label_sets=["foo_bar", "zip_zap"], label_maps=[0, 1],
                        n_demo_sets=4, order_design="balanced")


def test_exp1_confirmatory_path(tiny, tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()

    class Run(io.Run):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    # " zap" is one token for Qwen (checked) but two for the GPT-2 test tokenizer
    import icl_geometry.tasks.prompts as prompts_mod

    domains = load_domains()
    domains["label_sets"]["zip_zap"] = [" zip", " pop"]
    monkeypatch.setattr(prompts_mod, "load_domains", lambda: domains)
    val = make_run(tmp_path, tiny, "val", design("val"), ("query_item", "decision"))
    test = make_run(tmp_path, tiny, "test", design("test"), ("query_item", "decision"))
    items = exp1_items(PromptConfig(name="x", experiment="exp1", split="val"), load_domains())
    names = sorted(items.item)  # the scripts read the whole bank, as a real neutral cache has
    fake = (neutral_states(tiny, names, batch_size=64), {it: i for i, it in enumerate(names)},
            tmp_path / "neutral_tiny")
    feats = pd.DataFrame({"item": names, "template": "arrow", "n_tokens": 1,
                          "zipf": np.linspace(3, 5, len(names))})

    def new_runs(before):
        return [p for p in root.iterdir() if p not in before]

    def run(script, argv, patch=True):
        mod = load_script(script)
        if patch:
            for name, value in (("neutral_reps", lambda model: fake),
                                ("item_features", lambda model, bank="categories": feats)):
                if hasattr(mod, name):
                    monkeypatch.setattr(mod, name, value)
        before = set(root.iterdir())
        run_main(mod, monkeypatch, argv)
        (out,) = new_runs(before)
        return str(out)

    exp1 = run("run_exp1_analysis", ["--model", "tiny", "--behavior", val, test,
                                     "--select-split", "val", "--eval-split", "test",
                                     "--n-boot", "20", "--n-perm", "20", "--n-draws", "5"])
    s1 = json.loads(open(f"{exp1}/summary.json").read())
    assert {"rho", "ci95", "perm_p", "selected_layer"} <= set(s1)
    assert s1["null"] == "category relabelling"
    assert s1["equal_items_per_category"]["n_draws"] == 10
    # learner layer chosen on val, then fixed on test (review B7)
    plevel_val = run("run_exp1_prompt_level", ["--model", "tiny", "--behavior", val,
                                               "--n-boot", "20", "--n-perm", "10"])
    plevel = run("run_exp1_prompt_level", ["--model", "tiny", "--behavior", test,
                                           "--layer-from", plevel_val, "--n-boot", "20",
                                           "--n-perm", "10"])
    sp = json.loads(open(f"{plevel}/summary.json").read())
    sv = json.loads(open(f"{plevel_val}/summary.json").read())
    assert not sp["exploratory"] and sp["selected_layer"] == sv["selected_layer"]
    order = run("run_exp1_order", ["--behavior", test, "--prompt-level", plevel, "--exp1", exp1,
                                   "--n-boot", "20", "--n-perm", "50"], patch=False)
    pe = json.loads(open(f"{order}/summary.json").read())["pattern_effect"]
    assert 0 <= pe["p_one_sided"] <= 1
    p2 = run("run_exp1_p2", ["--behavior", test, "--n-boot", "50", "--n-perm", "50"],
             patch=False)  # P2 from the behavior alone
    s2 = json.loads(open(f"{p2}/summary.json").read())
    assert s2["split"] == "test" and len(s2["pattern_effect"]["ci95"]) == 2
    seq = run("run_exp1_sequence_theory", ["--behavior", test, "--fit-behavior", val,
                                           "--theory", exp1, "--n-boot", "10",
                                           "--n-boot-params", "5"], patch=False)
    ss = json.loads(open(f"{seq}/summary.json").read())
    assert ss["split"] == "test" and ss["fit_split"] == "val"
    assert ss["layer"] == s1["selected_layer"]  # the layer comes from val
    assert "loglik_gain_theory_over_order" in ss and ss["converged"]
    # frozen choices as they would be written at the freeze (small resample counts here)
    import yaml

    spec = yaml.safe_load((io.REPO_ROOT / "configs" / "confirmatory.yaml").read_text())
    spec |= {"frozen": True, "model": "tiny", "knowledge": None, "val_runs": {"exp1": val,
                                                                               "exp2": None}}
    spec["p1"] |= {"layer": s1["selected_layer"], "min_perm": 20}
    spec["p2"] |= {"min_perm": 50, "min_boot": 50}
    spec["p6"] |= {"method": "B", "representation": "full", "layer": s1["selected_layer"]}
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(yaml.safe_dump(spec))
    conf = run("run_confirmatory", ["--p1", exp1, "--p2", p2, "--p6", seq, "--frozen",
                                    str(frozen), "--dry-run"], patch=False)
    fam = pd.read_csv(f"{conf}/family.csv")
    assert list(fam.test) == ["P1", "P2", "P3", "P4", "P5", "P6"]
    cs = json.loads(open(f"{conf}/summary.json").read())
    assert cs["missing"] == ["P3", "P4", "P5"] and not cs["confirmatory"]
    # P1, P2 and P6 match the frozen choices; only P6's small n_boot is flagged (plus the
    # provenance notes: the frozen file came from the command line, the tree may be dirty)
    assert [p for p in cs["problems"] if p.startswith("P")] == \
        ["P6: 10 bootstrap draws requested, fewer than 2000"]


def test_exp2_h2_with_jackknife_and_equivalence_feeds_the_family(tiny, tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()

    class Run(io.Run):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    cfg = PromptConfig(name="e2", experiment="exp2", split="val", m=[2], domains=["numbers"],
                       label_sets=["foo_bar"], n_demo_sets=2, n_orders=1,
                       conditions=["main", "random_label"])
    run = make_run(tmp_path, tiny, "exp2", cfg, ("query_item", "decision"))
    mod = load_script("run_exp2_h2")
    run_main(mod, monkeypatch, ["--run", run, "--windows", "query_item:1-2,decision:2-3",
                                "--n-boot", "10", "--n-perm", "10", "--n-jobs", "1",
                                "--equivalence-delta", "0.01", "--group-by", "domain,cued_attr"])
    (h2,) = list(root.iterdir())
    w = pd.read_csv(h2 / "h2_windows.csv")
    q = w[(w.position == "query_item") & (w.claim == "h2_delta_snr_cued")].iloc[0]
    assert np.isfinite(q.jack_se) and 0 <= q.tost_p <= 1
    assert w[w.position == "decision"].tost_p.isna().all()
    assert (w[w.position == "decision"].null == "twin").all()
    conf = load_script("run_confirmatory")
    run_main(conf, monkeypatch, ["--h2", str(h2), "--dry-run"])  # a val run: not confirmatory
    out = [p for p in root.iterdir() if p != h2][0]
    fam = pd.read_csv(out / "family.csv").set_index("test")
    assert fam.loc[["P3", "P4"]].p.notna().all() and fam.loc["P4", "ci_level"] == 0.9
    problems = json.loads((out / "summary.json").read_text())["problems"]
    assert any("not on test prompts" in p for p in problems)
