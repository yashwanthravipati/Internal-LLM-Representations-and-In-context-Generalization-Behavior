"""Component ablation (D-040) on a tiny randomly initialised hybrid Qwen3.5 (three Gated DeltaNet
blocks and one full-attention block) and on the tiny Llama of conftest."""

import numpy as np
import pytest
import torch

from icl_geometry.models.ablation import (
    Component,
    ablated_label_logps,
    capture_components,
    components,
    label_set_means,
    site,
    write_size,
)
from icl_geometry.models.loading import LoadedModel
from icl_geometry.models.patching import Patch, capture_states, patched_label_logps


@pytest.fixture(scope="module")
def qwen():
    transformers = pytest.importorskip("transformers")
    try:
        from transformers.models.qwen3_5 import configuration_qwen3_5 as cq
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    except ImportError:
        pytest.skip("transformers has no Qwen3.5")
    from icl_geometry.models.fast_kernels import patch_qwen3_5_conv

    patch_qwen3_5_conv()
    try:
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 tokenizer not available")
    tok.padding_side = "right"
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = cq.Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=6,
        layer_types=["linear_attention", "linear_attention", "full_attention",
                     "linear_attention"], max_position_embeddings=128)
    model = mq.Qwen3_5ForCausalLM(cfg).eval()
    return LoadedModel("tiny-qwen3.5", model, tok, torch.device("cpu"), torch.float32)


def _seqs(lm):
    texts = ["dog -> foo, cat -> foo, oak -> bar, fern -> bar, bat ->",
             "oak -> bar, dog -> foo, fern -> bar, cat -> foo, elm ->",
             "a -> foo, b -> bar, c ->"]
    ids = [lm.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    labs = [(lm.tokenizer.encode(" foo")[0], lm.tokenizer.encode(" bar")[0])] * len(ids)
    return ids, labs, [len(s) - 1 for s in ids]


def test_component_listing(qwen, tiny):
    comps = components(qwen)
    kinds = [(c.layer, c.kind) for c in comps]
    assert kinds.count((0, "linear")) == 4 and kinds.count((2, "attn")) == 4
    assert [c for c in comps if c.kind == "mlp"] == [Component(i, "mlp") for i in range(4)]
    assert len(comps) == 3 * 4 + 4 + 4
    assert len(components(tiny)) == 3 * (4 + 1)  # Llama: every block has attention heads
    for c in comps:
        assert Component.parse(c.name) == c


def test_own_values_reproduce_the_unablated_run(qwen, tiny):
    for lm in (qwen, tiny):
        ids, labs, last = _seqs(lm)
        base = ablated_label_logps(lm, ids, labs, last, {}, batch_size=2)
        np.testing.assert_allclose(base, patched_label_logps(lm, ids, labs, [[] for _ in ids]),
                                   atol=1e-5)
        comps = components(lm)
        own = capture_components(lm, ids, last, comps, batch_size=2)
        out = ablated_label_logps(lm, ids, labs, last, own, batch_size=2)
        np.testing.assert_allclose(out, base, atol=1e-5)


def test_each_kind_changes_the_output_and_batching_does_not_matter(qwen):
    ids, labs, last = _seqs(qwen)
    base = ablated_label_logps(qwen, ids, labs, last, {})
    rng = np.random.default_rng(0)
    for c in (Component(0, "linear", 1), Component(2, "attn", 3), Component(3, "mlp")):
        own = capture_components(qwen, ids, last, [c])[c]
        v = {c: own + rng.normal(0, 1, own.shape).astype(np.float32)}
        a1 = ablated_label_logps(qwen, ids, labs, last, v, batch_size=1)
        a3 = ablated_label_logps(qwen, ids, labs, last, v, batch_size=3)
        np.testing.assert_allclose(a1, a3, atol=1e-5)
        assert np.abs(a1 - base).max() > 1e-4, c.name


def test_head_slices_map_to_their_output_columns(qwen):
    """Replacing head h's slice by v changes the projection's output at the token by exactly
    W[:, slice] (v - x) and leaves the other tokens alone."""
    ids, labs, last = _seqs(qwen)
    rng = np.random.default_rng(1)
    for c in (Component(1, "linear", 2), Component(2, "attn", 1)):
        mod, where, sl = site(qwen, c)
        assert where == "in"
        x = capture_components(qwen, ids, last, [c])[c]
        v = x + rng.normal(0, 1, x.shape).astype(np.float32)
        outs = {}
        for name, vals in (("base", {}), ("abl", {c: v})):
            got = {}
            h = mod.register_forward_hook(lambda m, a, o, got=got: got.setdefault("o", o.clone()))
            try:
                for i in range(len(ids)):  # one prompt at a time: no padding rows
                    got.clear()
                    ablated_label_logps(qwen, [ids[i]], [labs[i]], [last[i]],
                                        {k: w[i:i + 1] for k, w in vals.items()})
                    outs[(name, i)] = got["o"][0].detach().numpy()
            finally:
                h.remove()
        W = mod.weight[:, sl].detach().numpy()
        for i in range(len(ids)):
            d = outs[("abl", i)] - outs[("base", i)]
            np.testing.assert_allclose(d[last[i]], W @ (v[i] - x[i]), atol=1e-5)
            assert np.abs(d[: last[i]]).max() < 1e-6  # earlier tokens untouched


def test_last_mlp_ablation_equals_patching_the_final_state(qwen):
    """The last block's output is (state before its MLP) + MLP output, so replacing the MLP's
    output by v is the same as patching the final state with h - mlp + v."""
    ids, labs, last = _seqs(qwen)
    c = Component(qwen.n_layers - 1, "mlp")
    mlp = capture_components(qwen, ids, last, [c])[c]
    h = capture_states(qwen, ids, last)[:, qwen.n_layers]
    v = np.random.default_rng(2).normal(0, 1, mlp.shape).astype(np.float32)
    out = ablated_label_logps(qwen, ids, labs, last, {c: v})
    ref = patched_label_logps(qwen, ids, labs, [[Patch(last[i], qwen.n_layers,
                                                       h[i] - mlp[i] + v[i])]
                                                for i in range(len(ids))])
    np.testing.assert_allclose(out, ref, atol=1e-4)


def test_means_and_write_size(qwen):
    vals = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 4.0]], dtype=np.float32)
    ls = np.array(["a", "a", "b", "b"])
    m = label_set_means(vals, ls, np.ones(4, bool))
    np.testing.assert_allclose(m["a"], [2, 0])
    np.testing.assert_allclose(m["b"], [0, 3])
    with pytest.raises(ValueError):
        label_set_means(vals, ls, np.array([True, True, False, False]))
    c = Component(3, "mlp")  # identity write: deviations are +-1 in one coordinate
    assert write_size(qwen, c, vals, m, ls) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ablated_label_logps(qwen, *_seqs(qwen)[:3], {c: np.zeros((1, 32), np.float32)})


# ---------------------------------------------------------------------------
# analysis/ablation.py
# ---------------------------------------------------------------------------


def test_push_and_evidence_split_the_change():
    from icl_geometry.analysis.ablation import push_and_evidence

    pa = np.array(["continues", "continues", "breaks", "breaks", "none"])
    # a pure habit carrier: ablating it lowers the margin by 1 where the pattern helped and
    # raises it by 1 where it hurt -> order push -1, evidence 0
    r = push_and_evidence(np.array([-1, -1, 1, 1, 0.0]), pa)
    assert r["order_push"] == -1 and r["evidence"] == 0 and r["none"] == 0
    # a pure evidence carrier: the margin drops by 0.5 everywhere
    r = push_and_evidence(np.full(5, -0.5), pa)
    assert r["order_push"] == 0 and r["evidence"] == -0.5 and r["none"] == -0.5
    r = push_and_evidence(np.array([[-1, -1, 1, 1, 0.0], [0, 0, 0, 0, 2.0]]), pa)
    np.testing.assert_allclose(r["order_push"], [-1, 0])
    np.testing.assert_allclose(r["none"], [0, 2])


def _table():
    import pandas as pd

    rows = []
    for i in range(10):
        rows.append({"name": f"L{i}.linear0", "kind": "linear", "write_size": float(i),
                     "order_push": -0.1 * i + 0.35})
    for i in range(6):
        rows.append({"name": f"L{i}.mlp", "kind": "mlp", "write_size": float(10 * i),
                     "order_push": 0.1})
    return pd.DataFrame(rows)


def test_rank_and_matched_draws():
    from icl_geometry.analysis.ablation import draw_matched, rank_habit, size_percentiles

    t = _table()
    ranked = rank_habit(t)
    assert ranked == [f"L{i}.linear0" for i in (9, 8, 7, 6, 5, 4)]  # order_push < 0 only
    pct = size_percentiles(t)
    assert pct.between(0, 1).all()
    rng = np.random.default_rng(0)
    sel = ["L9.linear0", "L5.mlp"]
    for _ in range(20):
        ctrl = draw_matched(sel, t, set(ranked), rng)
        assert ctrl[0].endswith("linear0") and ctrl[0] not in ranked
        assert ctrl[1].endswith("mlp") and ctrl[1] != "L5.mlp"
        assert len(set(ctrl)) == 2
    # the largest free linear head (L3) is the closest in size to L9 once L4-L9 are excluded
    assert draw_matched(["L9.linear0"], t, set(ranked), rng, band=0.01) == ["L3.linear0"]
    with pytest.raises(ValueError):
        draw_matched(["L9.linear0"] * 5, t, set(ranked), rng)  # only 4 free linear heads


def test_choose_k_respects_the_damage_check():
    import pandas as pd

    from icl_geometry.analysis.ablation import choose_k

    st = pd.DataFrame({"k": [1, 2, 4], "reduction_beyond_matched": [0.1, 0.3, 0.5],
                       "none_drop_beyond_matched": [0.0, 0.01, 0.05]})
    assert choose_k(st, 0.02) == (2, True)
    assert choose_k(st, 0.10) == (4, True)
    assert choose_k(st.assign(none_drop_beyond_matched=[0.2, 0.1, 0.3]), 0.02) == (2, False)


# ---------------------------------------------------------------------------
# scripts/run_ablation.py end to end on the tiny hybrid Qwen
# ---------------------------------------------------------------------------


def test_run_ablation_select_then_test(qwen, tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys

    import pandas as pd
    import yaml

    from icl_geometry import io
    from icl_geometry.tasks.prompts import PromptConfig, generate, load_domains

    def relabel(rec, new):
        swap = {" foo": new[0], " bar": new[1]}
        r = json.loads(json.dumps(rec))
        r["prompt_id"] += "-rb"
        r["label_set"] = "red_blue"
        for key in ("correct_label", "incorrect_label"):
            r[key] = swap[r[key]]
        for d in r["demos"]:
            d["label"] = swap[d["label"]]
        r["text"] = r["text"].replace(" foo", new[0]).replace(" bar", new[1])
        return r

    paths = {}
    for split in ("val", "test"):
        cfg = PromptConfig(name=f"t_{split}", experiment="exp1", split=split,
                           categories=["bird", "tool", "fruit", "vehicle"], m=[2],
                           label_sets=["foo_bar"], n_demo_sets=12, order_design="balanced")
        recs = generate(cfg)
        recs += [relabel(r, (" red", " blue")) for r in recs]
        paths[split] = tmp_path / f"{split}.jsonl"
        io.write_jsonl(recs, paths[split])
    doms = load_domains()
    doms["label_sets"] = doms["label_sets"] | {"red_blue": [" red", " blue"]}
    root = tmp_path / "results"
    root.mkdir()
    run_cls = io.Run

    class Run(run_cls):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    monkeypatch.syspath_prepend(str(io.REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("run_ablation",
                                                  io.REPO_ROOT / "scripts" / "run_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_model", lambda name: qwen)
    monkeypatch.setattr(mod.rs, "load_domains", lambda: doms)

    def run(argv):
        before = set(root.iterdir())
        monkeypatch.setattr(sys, "argv", ["x", *argv])
        mod.main()
        (out,) = list(set(root.iterdir()) - before)
        return out

    sel = run(["--mode", "select", "--model", "tiny", "--prompt-set", str(paths["val"]),
               "--n-scan", "60", "--n-select", "90", "--ks", "1,2,4", "--n-matched", "2",
               "--n-test-matched", "2", "--batch-size", "32"])
    s = json.loads((sel / "summary.json").read_text())
    comps = pd.read_csv(sel / "components.csv")
    assert len(comps) == s["n_components"] == 20 and comps.write_size.gt(0).all()
    ranked = comps[comps.order_push < 0].sort_values("order_push").name.tolist()
    assert s["ranked"] == ranked and comps["rank"].notna().sum() == len(ranked)
    assert s["selected_components"] == ranked[: s["selected_k"]]
    assert len(s["test_controls"]) == 2
    for ctrl in s["test_controls"]:
        assert not set(ctrl) & set(ranked[:4])
        kinds = comps.set_index("name").kind
        assert sorted(kinds[ctrl]) == sorted(kinds[s["selected_components"]])
    npz = np.load(sel / "scan.npz")
    assert npz["delta"].shape == (20, s["n_scan"])
    # the scan's order push is the per-prompt change summarised
    p = pd.read_parquet(sel / "select_prompts.parquet")
    st = pd.read_csv(sel / "selection.csv")
    assert list(st.k) == [k for k in (1, 2, 4) if k <= len(ranked)]
    for k in st.k:
        acc = (p[f"margin_top{k}"] > 0).mean()
        assert st.set_index("k").accuracy[k] == pytest.approx(acc)

    ev = [n for n in comps.sort_values("evidence").name if n not in s["selected_components"]][:2]
    xs = tmp_path / "extra.yaml"
    xs.write_text(yaml.safe_dump({"extra_sets": {"evidence": ev, "top2": ranked[:2]}}))
    out = run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["test"]),
               "--select-from", str(sel), "--limit", "150", "--random-limit", "60",
               "--n-boot", "50", "--batch-size", "32", "--extra-sets", str(xs)])
    c = pd.read_csv(out / "conditions.csv").set_index("condition")
    assert set(c.index) == {"unablated", "ablated", "matched_0", "matched_1", "evidence", "top2"}
    assert c.n["matched_0"] <= 60 < c.n["ablated"] and c.n["evidence"] == c.n["matched_0"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"extra_sets": {"ablated": ev}}))
    with pytest.raises(SystemExit):  # reserved condition names are refused
        run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["test"]),
             "--select-from", str(sel), "--limit", "60", "--extra-sets", str(bad)])
    # the pure ranking, reusing the first run's scan
    pure = run(["--mode", "select", "--model", "tiny", "--prompt-set", str(paths["val"]),
                "--n-scan", "60", "--n-select", "90", "--ks", "1,2", "--n-matched", "2",
                "--n-test-matched", "2", "--batch-size", "32", "--ranking", "pure",
                "--scan-from", str(sel)])
    sp = json.loads((pure / "summary.json").read_text())
    np.testing.assert_allclose(np.load(pure / "scan.npz")["delta"], npz["delta"], atol=1e-6)
    assert np.load(pure / "scan.npz")["prompt_ids"].dtype.kind == "U"
    want = comps[(comps.order_push < 0) & (comps.evidence >= 0)].sort_values(
        ["order_push", "name"]).name.tolist()
    assert sp["ranking"] == "pure" and sp["ranked"] == want
    with pytest.raises(SystemExit):  # a scan of other prompts can't be reused
        run(["--mode", "select", "--model", "tiny", "--prompt-set", str(paths["val"]),
             "--n-scan", "48", "--n-select", "60", "--ks", "1", "--ranking", "pure",
             "--scan-from", str(sel)])
    b = pd.read_csv(out / "beyond_matched.csv")
    assert (b.ci_low <= b.ci_high).all()
    pr = pd.read_parquet(out / "prompts.parquet")
    assert pr.margin_matched_0.notna().sum() == c.n["matched_0"]
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["extra"]["selected_components"] == s["selected_components"]
    with pytest.raises(SystemExit):  # test mode refuses val prompts
        run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["val"]),
             "--select-from", str(sel)])
    smoke = run(["--mode", "select", "--model", "tiny", "--prompt-set", str(paths["val"]),
                 "--n-scan", "60", "--n-select", "60", "--ks", "1", "--n-matched", "2",
                 "--max-components", "8"])
    with pytest.raises(SystemExit):  # a smoke select run can't feed a test
        run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["test"]),
             "--select-from", str(smoke), "--limit", "60"])


# ---------------------------------------------------------------------------
# scripts/run_ablation_observer.py helpers (synthetic data, no model)
# ---------------------------------------------------------------------------


def _observer_module():
    import importlib.util
    import sys

    from icl_geometry import io

    sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_ablation_observer", io.REPO_ROOT / "scripts" / "run_ablation_observer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic(n=4000, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    cats = [f"c{i}" for i in range(8)]
    a = rng.choice(cats, n)
    b = np.array([rng.choice([c for c in cats if c != x]) for x in a])
    lab = rng.choice([" foo", " bar"], n)
    Q, E = rng.normal(0, 1, n), rng.normal(0, 1, n)
    off = np.where(lab == " foo", 0.5, -0.5)
    noise = rng.normal(0, 0.3, n)
    return pd.DataFrame({"a": a, "b": b, "correct_label": lab, "Q": Q, "E": E,
                         "margin_unablated": off + 2.0 * Q + 1.0 * E + noise,
                         "margin_abl": off + 0.5 * Q + 1.0 * E + noise})


def test_observer_ratios_recover_known_scalings():
    mod = _observer_module()
    df = _synthetic()
    est, draws = mod.profiles(df, ["margin_unablated", "margin_abl"], 200)
    rq = mod.ratio(est, draws, "beta_Q", 1, 0)
    re = mod.ratio(est, draws, "beta_E", 1, 0)
    assert rq["estimate"] == pytest.approx(0.25, abs=0.02)
    assert re["estimate"] == pytest.approx(1.0, abs=0.03)
    assert rq["ci_low"] <= rq["estimate"] <= rq["ci_high"] < 1
    t = mod.profile_table(est, draws, ["margin_unablated", "margin_abl"])
    assert list(t.condition) == ["unablated", "abl"]
    assert t.beta_Q.iloc[0] == pytest.approx(2.0, abs=0.05)


def test_theory_rho_change(tmp_path, monkeypatch):
    import json

    from icl_geometry import io

    mod = _observer_module()
    df = _synthetic(3000).assign(split="test")
    tasks = df.groupby(["a", "b"]).size().reset_index()[["a", "b"]]
    rng = np.random.default_rng(1)
    tasks["theory_error"] = rng.uniform(0, 0.5, len(tasks))
    # the ablated margins track the theory more closely than the unablated ones
    th = df.merge(tasks, on=["a", "b"]).theory_error.to_numpy()
    df["margin_abl"] = 3 - 8 * th + rng.normal(0, 0.1, len(df))
    df["margin_unablated"] = df.margin_abl + rng.normal(0, 3, len(df))
    d = tmp_path / "theory"
    d.mkdir()
    tasks.assign(layer=5, split="test", m=2).to_parquet(d / "tasks.parquet")
    (d / "summary.json").write_text(json.dumps({"selected_layer": 5}))
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    out = mod.theory_rho_change(df, "theory", 200)
    assert out["n_tasks"] == len(tasks) and out["layer"] == 5
    assert out["rho_ablated"] > out["rho_unablated"] and out["ci_low"] <= out["difference"]
    assert out["difference"] <= out["ci_high"]
