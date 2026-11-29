"""End-to-end smoke tests of the T-027/T-046 analysis scripts: real prompt sets, states from a
tiny random model (see test_demo_states.py), outputs in a temporary results directory. They
check the plumbing, not any result."""

import importlib.util
import json
import shutil
import sys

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
    assert comp.groupby("representation").layer.nunique().eq(2).all()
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
