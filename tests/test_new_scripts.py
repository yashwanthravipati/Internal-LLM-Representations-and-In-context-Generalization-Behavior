"""End-to-end smoke tests of the T-027/T-046 analysis scripts: real prompt sets, states from a
tiny random model (see test_demo_states.py), outputs in a temporary results directory. They
check the plumbing, not any result."""

import importlib.util
import json
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from icl_geometry import io
from icl_geometry.behavior.scoring import score_records
from icl_geometry.tasks.prompts import PromptConfig, generate

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
CATS = ["bird", "tool", "fruit", "vehicle"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, io.REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_run(tmp, lm, name, cfg: PromptConfig, positions):
    """A behavior run directory and activation cache, as run_behavior.py writes them."""
    recs = generate(cfg)
    pset = tmp / f"{name}.jsonl"
    io.write_jsonl(recs, pset)
    df, st = score_records(lm, recs, batch_size=8, calibrate=False, positions=positions)
    run = tmp / name
    run.mkdir()
    rc = io.RunConfig(exp=cfg.experiment, model="tiny", prompt_set=str(pset), desc=name)
    (run / "config.yaml").write_text(yaml.safe_dump(rc.to_dict()))
    df.to_parquet(run / "behavior.parquet")
    per = [p for p in positions if p != "demo_items"]
    w = io.ActivationWriter(tmp / f"cache_{name}", list(df.prompt_id), per, lm.n_layers + 1,
                            lm.d_model)
    for p in per:
        w.write(list(range(len(df))), p, st[p])
    if "demo_items" in positions:
        d = st["demo_items"]
        w.write_demo_states(d.states, d.index, d.contexts, d.state_indices)
    cache = w.close()
    (run / "metadata.json").write_text(json.dumps({"activation_cache": str(cache)}))
    return str(run)


@pytest.fixture
def results_root(tmp_path, monkeypatch):
    root = tmp_path / "results"
    root.mkdir()

    class Run(io.Run):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    return root


def run_main(mod, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    mod.main()


def only_run(root):
    (d,) = list(root.iterdir())
    return d


def exp1_cfg(**kw):
    base = dict(name="t", experiment="exp1", split="val", categories=CATS, m=[2],
                label_sets=["foo_bar"], n_demo_sets=2, n_orders=1)
    return PromptConfig(**(base | kw))


def test_incontext_and_alignment_scripts(tiny, tmp_path, results_root, monkeypatch):
    run = make_run(tmp_path, tiny, "exp1", exp1_cfg(),
                   ("query_item", "decision", "demo_items"))
    run_main(load_script("run_exp1_incontext"), monkeypatch,
             ["--run", run, "--n-boot", "20", "--state-step", "1"])
    d = only_run(results_root)
    prof = pd.read_csv(d / "layer_profile.csv")
    assert len(prof) == tiny.n_layers + 1 and (d / "REPORT.md").exists()
    learners = json.loads((d / "summary.json").read_text())["learners"]
    assert {"prototype", "exemplar"} <= set(learners)

    for p in results_root.iterdir():
        shutil.rmtree(p)
    run_main(load_script("run_readout_alignment"), monkeypatch,
             ["--run", run, "--decoder", "prototype", "--state-step", "2"])
    d = only_run(results_root)
    prof = pd.read_csv(d / "profile.csv")
    assert set(prof.position) == {"query_item", "decision"}
    assert {"all", "m=2 breaks", "m=2 continues", "m=2 none"} <= set(prof.stratum)


def test_context_geometry_script(tiny, tmp_path, results_root, monkeypatch):
    run = make_run(tmp_path, tiny, "fixed", exp1_cfg(n_queries_per_class=-1), ("query_item",))
    nod = make_run(tmp_path, tiny, "nodemo",
                   PromptConfig(name="n", experiment="nodemo", split="val",
                                nodemo_banks=["exp1"]), ("query_item",))
    run_main(load_script("run_context_geometry"), monkeypatch,
             ["--run", run, "--nodemo", nod, "--capacity-draws", "4", "--n-boot", "20",
              "--state-step", "2"])
    prof = pd.read_csv(only_run(results_root) / "profile.csv")
    assert (prof.attribute == "category").all() and prof.n_contexts.min() > 0
    assert prof.loo_accuracy_nodemo.between(0, 1).all()


def test_label_readout_script(tiny, tmp_path, results_root, monkeypatch):
    from icl_geometry.lens.jlens_wrapper import Lens

    run = make_run(tmp_path, tiny, "exp1", exp1_cfg(), ("decision",))
    mod = load_script("run_exp1_label_readout")
    monkeypatch.setattr(mod, "load_model", lambda model_id: tiny)
    monkeypatch.setattr(mod.Lens, "load", classmethod(
        lambda cls, model_id: Lens("tiny", {i: torch.eye(tiny.d_model)
                                            for i in range(tiny.n_layers - 1)}, 0)))
    run_main(mod, monkeypatch, ["--run", run])
    d = only_run(results_root)
    res = pd.read_parquet(d / "readout.parquet")
    assert res.layer.nunique() == tiny.n_layers - 1
    prof = pd.read_csv(d / "profile.csv")
    assert set(prof.pattern_answer) <= {"continues", "breaks", "none"}


def test_lens_codes_geometry_and_sequence_theory(tiny, tmp_path, results_root, monkeypatch):
    """Methods A and B end to end: lens codes of tiny neutral states, the representation
    comparison, then the sequence-prior probit on the comparison's SNR."""
    from icl_geometry.lens.jlens_wrapper import Lens
    from icl_geometry.models.neutral import neutral_states
    from icl_geometry.tasks.prompts import exp1_items, load_domains

    run = make_run(tmp_path, tiny, "exp1", exp1_cfg(), ("decision",))
    items = exp1_items(PromptConfig(name="x", experiment="exp1", split="val"), load_domains())
    items = sorted(items[items.category.isin(CATS)].item)
    states = neutral_states(tiny, items, batch_size=32)
    neutral_dir = tmp_path / "neutral_tiny"
    neutral_dir.mkdir()
    fake = (states, {it: i for i, it in enumerate(items)}, neutral_dir)
    monkeypatch.setattr(io, "CACHE_DIR", tmp_path / "cache")

    codes = load_script("make_lens_codes")
    monkeypatch.setattr(codes, "neutral_reps", lambda model: fake)
    monkeypatch.setattr(codes, "load_model", lambda model_id: tiny)
    monkeypatch.setattr(codes.Lens, "load", classmethod(
        lambda cls, model_id: Lens("tiny", {i: torch.eye(tiny.d_model)
                                            for i in range(tiny.n_layers - 1)}, 0)))
    run_main(codes, monkeypatch, ["--model", "tiny", "--layers", "0,1", "--k", "4",
                                  "--vocab-size", "300", "--concepts", "20"])
    codes_dir = tmp_path / "cache" / "tiny" / "lenscodes_neutral_tiny"
    assert (codes_dir / "layer_1.npz").exists()
    for p in results_root.iterdir():
        shutil.rmtree(p)

    geom = load_script("run_exp1_lens_geometry")
    monkeypatch.setattr(geom, "neutral_reps", lambda model: fake)
    run_main(geom, monkeypatch, ["--model", "tiny", "--behavior", run, "--codes",
                                 str(codes_dir), "--n-boot", "20", "--n-random", "1"])
    gdir = only_run(results_root)
    comp = pd.read_csv(gdir / "comparison.csv")
    assert {"full", "jspace", "jspace_logit", "concepts", "concepts_logit"} <= \
        set(comp.representation)
    n_layers = comp.groupby("representation").layer.nunique()
    assert n_layers.drop("full").eq(2).all()
    assert n_layers["full"] == tiny.n_layers + 1  # full: every state, as P1 (review B4)
    assert set(comp[comp.representation == "full"].state) == set(range(tiny.n_layers + 1))
    summ = json.loads((gdir / "summary.json").read_text())
    best_full = comp[comp.representation == "full"].sort_values("rho_within_m").layer.iloc[-1]
    assert summ["selected_layer_by_representation"]["full"] == best_full
    tasks = pd.read_parquet(gdir / "tasks.parquet")
    assert {"snr", "theory_error", "representation", "layer", "split"} <= set(tasks.columns)
    for p in results_root.iterdir():
        if p != gdir:
            shutil.rmtree(p)

    seq = load_script("run_exp1_sequence_theory")
    run_main(seq, monkeypatch, ["--behavior", run, "--theory", str(gdir),
                                "--representation", "jspace", "--n-boot", "20"])
    sdir = [p for p in results_root.iterdir() if p != gdir][0]
    cv = pd.read_csv(sdir / "cv.csv")
    assert set(cv.model) == {"theory", "theory_alpha", "order", "theory + order"}
    assert cv.loglik.lt(0).all()
    params = pd.read_csv(sdir / "params.csv")
    assert "alpha" in set(params.parameter)


def test_sequence_theory_fit_on_one_run_evaluate_on_another(tiny, tmp_path, results_root,
                                                           monkeypatch):
    """Confirmatory mode: parameters from the fit run, scores on the eval run, and the layer
    taken from the fit run's theory."""
    val = make_run(tmp_path, tiny, "val", exp1_cfg(), ("decision",))
    test = make_run(tmp_path, tiny, "test", exp1_cfg(split="test"), ("decision",))
    theory = tmp_path / "theory"
    theory.mkdir()
    rows = []
    for split, run in (("val", val), ("test", test)):
        b = pd.read_parquet(f"{run}/behavior.parquet")
        p = pd.DataFrame(io.read_jsonl(yaml.safe_load(open(f"{run}/config.yaml"))["prompt_set"]))
        d = p.merge(b, on="prompt_id")
        for (pair, qa, m), _ in d.groupby([d.category_pair.map(tuple),
                                           d.query_attrs.map(lambda q: q["category"]), "m"]):
            other = pair[1] if pair[0] == qa else pair[0]
            for layer in (3, 5):
                rows.append({"a": qa, "b": other, "m": m, "layer": layer, "split": split,
                             "snr": 1.0 if layer == 3 else 9.9})
    pd.DataFrame(rows).to_parquet(theory / "tasks.parquet")
    (theory / "summary.json").write_text(json.dumps({"selected_layer": 3}))
    run_main(load_script("run_exp1_sequence_theory"), monkeypatch,
             ["--behavior", test, "--fit-behavior", val, "--theory", str(theory),
              "--n-boot", "10"])
    s = json.loads((only_run(results_root) / "summary.json").read_text())
    assert s["split"] == "test" and s["fit_split"] == "val" and s["layer"] == 3
    assert not s["exploratory"]


def test_patching_script_both_designs(tiny, tmp_path, results_root, monkeypatch):
    mod = load_script("run_patching")
    monkeypatch.setattr(mod, "load_model", lambda model_id: tiny)
    cfgs = {"exp2": PromptConfig(name="p2", experiment="exp2", split="val", m=[2],
                                 domains=["numbers"], label_sets=["foo_bar"], n_demo_sets=1,
                                 n_orders=1, n_queries_per_cell=-1,
                                 conditions=["main", "random_label", "swapped_cue"]),
            "exp1-order": exp1_cfg(order_design="patch_pairs")}
    for design, cfg in cfgs.items():
        pset = tmp_path / f"{design}.jsonl"
        io.write_jsonl(generate(cfg), pset)
        run_main(mod, monkeypatch, ["--design", design, "--model", "tiny", "--prompt-set",
                                    str(pset), "--query-window", "1-2", "--decision-window",
                                    "2-3", "--n-boot", "20", "--limit", "12"])
        d = only_run(results_root)
        summ = pd.read_csv(d / "summary.csv")
        if design == "exp2":
            assert set(summ.condition) == {"item <- shuffled", "item <- other cue",
                                           "decision <- other cue", "decision <- shuffled"}
            res = pd.read_parquet(d / "patched.parquet")
            oc = res[res.source == "other_cue"]
            # review C1: the other-cue source's own answer is the target's wrong answer
            assert len(oc) and (oc.source_correct != oc.source_own_correct).all()
            # patching the whole decision window's last state copies the source's answer
            last = summ[summ.condition == "decision <- other cue"].iloc[0]
            assert last.follows_source == 1.0 and abs(last.accuracy - last.source_accuracy) < 1e-9
        else:
            assert set(summ.position) == {"decision", "query_item"}
            assert summ.state.nunique() == tiny.n_layers
            # patching the last state at the decision position copies the source's answer
            last = summ[(summ.position == "decision") & (summ.state == tiny.n_layers)].iloc[0]
            assert abs(last.accuracy - last.source_accuracy) < 1e-9
        shutil.rmtree(d)


def test_human_geometry_and_sequence_theory_on_it(tiny, tmp_path, results_root, monkeypatch):
    from test_human_geometry import write_things

    from icl_geometry.models.neutral import neutral_states
    from icl_geometry.tasks.prompts import exp1_items, load_domains

    run = make_run(tmp_path, tiny, "exp1", exp1_cfg(), ("decision",))
    items = exp1_items(PromptConfig(name="x", experiment="exp1", split="val"), load_domains())
    items = items[items.category.isin(CATS)]
    names = sorted(items.item)
    states = neutral_states(tiny, names, batch_size=32)
    fake = (states, {it: i for i, it in enumerate(names)}, tmp_path / "neutral_tiny")
    # a fake THINGS embedding: every item but one, plus an ambiguous duplicate
    words = names[1:] + [names[2]]
    ids = [f"c{i}" for i in range(len(words))]
    things = tmp_path / "things"
    write_things(things, words, ids, np.random.default_rng(0).random((len(words), 66)))
    mod = load_script("run_exp1_human_geometry")
    monkeypatch.setattr(mod, "neutral_reps", lambda model: fake)
    run_main(mod, monkeypatch, ["--model", "tiny", "--behavior", run, "--things-dir",
                                str(things), "--n-boot", "20", "--min-items", "5"])
    d = only_run(results_root)
    s = json.loads((d / "summary.json").read_text())
    assert s["ambiguous_items"] == [names[2]] and set(s["categories"]) <= set(CATS)
    assert len(pd.read_csv(d / "rsa.csv")) == tiny.n_layers + 1
    seq = load_script("run_exp1_sequence_theory")
    run_main(seq, monkeypatch, ["--behavior", run, "--theory", str(d), "--representation",
                                "human", "--drop-missing", "--n-boot", "10"])
    sdir = [p for p in results_root.iterdir() if p != d][0]
    assert json.loads((sdir / "summary.json").read_text())["representation"] == "human"


def test_logit_script(tiny, tmp_path, results_root, monkeypatch):
    run = make_run(tmp_path, tiny, "exp1", exp1_cfg(n_demo_sets=6), ("decision",))
    b = pd.read_parquet(f"{run}/behavior.parquet")
    p = pd.DataFrame(io.read_jsonl(yaml.safe_load(open(f"{run}/config.yaml"))["prompt_set"]))
    d = p.merge(b, on="prompt_id")
    theory = tmp_path / "theory"
    theory.mkdir()
    rng = np.random.default_rng(0)
    rows = [{"a": qa, "b": (pair[1] if pair[0] == qa else pair[0]), "m": m, "layer": 3,
             "split": "val", "snr": rng.normal()}
            for (pair, qa, m), _ in d.groupby([d.category_pair.map(tuple),
                                               d.query_attrs.map(lambda q: q["category"]), "m"])]
    pd.DataFrame(rows).to_parquet(theory / "tasks.parquet")
    (theory / "summary.json").write_text(json.dumps({"selected_layer": 3}))
    run_main(load_script("run_exp1_logit"), monkeypatch, ["--behavior", run, "--theory",
                                                          str(theory), "--n-boot", "30"])
    out = only_run(results_root)
    coef = pd.read_csv(out / "coefficients.csv")
    assert {"with geometry", "order only"} == set(coef.model)
    assert "snr_z" in set(coef.term)
    assert {"boot_ci_low", "cluster_se", "naive_se"} <= set(coef.columns)


def test_h3_cross_fit_scores_fit_rows_out_of_fold():
    """Review C5: a val row's feature never uses axes fit on its own query item."""
    h3 = load_script("run_exp2_h3")
    items = [f"i{k}" for k in range(10)]
    both = pd.DataFrame({"query_item": [it for it in items for _ in range(3)],
                         "split": ["val", "val", "test"] * len(items)})
    fit = (both.split == "val").to_numpy()

    def feature(fm):  # rows of the same item among the fit rows
        own = both.query_item.to_numpy()
        return np.array([np.sum(fm & (own == it)) for it in own], dtype=float)

    out = h3.cross_fit(feature, both, fit, n_folds=5)
    assert (out[fit] == 0).all() and (out[~fit] == 2).all()


def test_exp2_robustness_script_on_the_val_groups(tiny, tmp_path, results_root, monkeypatch):
    """T-034 end to end (second review): only the val groups are evaluated, P3's statistic is
    in the table, and the per-layer transforms run."""
    from icl_geometry.models.neutral import neutral_states

    def cfg(split, m):
        return PromptConfig(name=f"r{split}", experiment="exp2", split=split, m=m,
                            domains=["numbers"], label_sets=["foo_bar"], n_demo_sets=2,
                            n_orders=1, conditions=["main", "random_label"])

    val = make_run(tmp_path, tiny, "rval", cfg("val", [2]), ("query_item", "decision"))
    test = make_run(tmp_path, tiny, "rtest", cfg("test", [2, 4]), ("query_item", "decision"))
    items = sorted({r["query_item"] for f in ("rval", "rtest")
                    for r in io.read_jsonl(tmp_path / f"{f}.jsonl")})
    fake = (neutral_states(tiny, items, batch_size=64), {it: i for i, it in enumerate(items)})
    mod = load_script("run_exp2_robustness")
    monkeypatch.setattr(mod, "neutral_lookup", lambda model: fake)
    run_main(mod, monkeypatch, ["--val-run", val, "--test-run", test, "--windows",
                                "query_item:1-2,decision:2-3", "--h3-layer", "2",
                                "--n-boot", "20", "--n-blocks", "5", "--min-n", "4"])
    out = only_run(results_root)
    summ = json.loads((out / "summary.json").read_text())
    assert summ["test_groups"] == 4 and summ["groups_evaluated"] == 2  # m = 4 only on test
    table = pd.read_csv(out / "robustness.csv")
    assert "h2_decision_selectivity" in set(table.claim)
    assert {"drop_top5_dims", "standardized"} <= set(table[table.variation == "transform"].level)
    assert set(table[table.variation == "m"].level.astype(str)) <= {"2"}
