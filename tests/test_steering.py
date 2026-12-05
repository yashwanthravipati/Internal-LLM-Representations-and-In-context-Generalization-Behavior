"""D-031: the order direction and its mean ablation, with known answers."""

import numpy as np
import pytest

from icl_geometry.analysis.steering import (
    category_bootstrap,
    implied_first,
    matched_random_directions,
    mean_ablate,
    order_direction,
    projection_variance,
    random_directions,
)
from icl_geometry.models.patching import Patch, capture_states, patched_label_logps
from icl_geometry.models.steering import ablated_label_logps


def test_implied_label():
    assert list(implied_first(["continues", "breaks", "continues", "breaks"],
                              [True, True, False, False])) == [True, False, False, True]
    with pytest.raises(ValueError):
        implied_first(["none"], [True])


def test_order_direction_recovers_the_planted_order_axis_not_the_category_axis():
    rng = np.random.default_rng(0)
    d, n = 64, 4000
    order_axis, cat_axis = np.eye(d)[0], np.eye(d)[1]
    pa = rng.choice(["continues", "breaks"], n)
    cf = rng.random(n) < 0.5
    imp = implied_first(pa, cf)
    # states: the implied label, the correct label (category) and whether the model is right
    # (continues) are all written into the state
    x = (2.0 * np.where(imp, 1, -1)[:, None] * order_axis
         + 3.0 * np.where(cf, 1, -1)[:, None] * cat_axis
         + 1.5 * (pa == "continues")[:, None] * np.eye(d)[2]
         + rng.normal(0, 1, (n, d)))
    out = order_direction(x, pa, cf)
    u = out["direction"]
    assert abs(u @ order_axis) > 0.97
    assert abs(u @ cat_axis) < 0.1 and abs(u @ np.eye(d)[2]) < 0.1
    assert np.isclose(np.linalg.norm(u), 1, atol=1e-5)
    assert abs(out["mean_proj"] - (x @ u).mean()) < 1e-6
    assert abs(out["category_direction"] @ cat_axis) > 0.97
    with pytest.raises(ValueError):  # a missing cell
        order_direction(x[cf], pa[cf], cf[cf])


def test_ablated_direction_is_orthogonal_to_the_correct_label_direction():
    """Late states can mix the order with the correct label (the answer): the raw order
    contrast then leans on the category axis, and the ablated direction must not."""
    rng = np.random.default_rng(5)
    d, n = 64, 4000
    order_axis, cat_axis = np.eye(d)[0], np.eye(d)[1]
    pa = rng.choice(["continues", "breaks"], n)
    cf = rng.random(n) < 0.5
    imp = implied_first(pa, cf)
    # the implied label leaks onto the category axis (unequal cell sizes would leave it in the
    # raw contrast; here it is written there directly)
    x = (2.0 * np.where(imp, 1, -1)[:, None] * (order_axis + 0.8 * cat_axis)
         + 3.0 * np.where(cf, 1, -1)[:, None] * cat_axis + rng.normal(0, 1, (n, d)))
    out = order_direction(x, pa, cf)
    assert out["category_cosine"] > 0.5
    assert abs(out["direction"] @ out["category_direction"]) < 1e-5
    assert abs(out["direction"] @ order_axis) > 0.95


def test_category_bootstrap_resamples_categories_not_pairs():
    """Prompts share categories: a category-level effect makes the category bootstrap wider
    than a bootstrap over pairs, and the point estimate sits inside it."""
    rng = np.random.default_rng(6)
    cats = [f"c{i}" for i in range(12)]
    eff = dict(zip(cats, rng.normal(0, 0.3, len(cats)), strict=True))
    a, b, v = [], [], []
    for x in cats:
        for y in cats:
            if x != y:
                a += [x] * 20
                b += [y] * 20
                v += list(eff[x] + rng.normal(0, 0.1, 20))
    a, b, v = np.array(a), np.array(b), np.array(v)
    draws = category_bootstrap({"v": v}, a, b, lambda mm: mm["v"], n_boot=500)
    assert np.isfinite(draws).all()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert lo < v.mean() < hi
    from icl_geometry.analysis.causal import group_bootstrap
    pair = np.char.add(np.char.add(a, "|"), b)
    pd_ = group_bootstrap({"v": v}, pair, lambda mm: mm["v"], 500)
    assert hi - lo > 1.5 * np.subtract(*np.percentile(pd_, [97.5, 2.5]))


def test_matched_random_directions_move_the_states_as_far_as_the_target():
    """Anisotropic states (a few high-variance axes, like a residual stream): isotropic random
    directions barely vary; matched ones hit the target variance, orthogonal to `exclude`."""
    rng = np.random.default_rng(4)
    d, n = 48, 3000
    scales = np.r_[np.full(3, 20.0), np.full(d - 3, 1.0)]
    x = rng.normal(size=(n, d)) * scales + 5.0
    u = np.eye(d)[0] * 0.6 + np.eye(d)[5] * 0.8  # mixes a high- and a low-variance axis
    target = projection_variance(x, u)
    iso = random_directions(d, 5, seed=1)
    assert max(projection_variance(x, r) for r in iso) < 0.5 * target
    m = matched_random_directions(x, target, 5, exclude=u, seed=2)
    assert m.shape == (5, d)
    np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose([projection_variance(x, r) for r in m], target, rtol=1e-3)
    assert np.abs(m @ u).max() < 1e-5
    assert np.abs(m @ m.T - np.eye(5)).max() > 0.01  # distinct draws
    with pytest.warns(UserWarning):  # beyond the top axis: the nearest extreme
        far = matched_random_directions(x, 1e6, 1, seed=3)
    assert projection_variance(x, far[0]) > 0.9 * 400


def test_mean_ablation_sets_the_projection_and_keeps_the_rest():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(5, 16)).astype(np.float32)
    u = random_directions(16, 1, seed=2)[0]
    out = mean_ablate(h, u, mean_proj=0.7)
    np.testing.assert_allclose(out @ u, 0.7, atol=1e-5)
    rest = h - np.outer(h @ u, u)
    np.testing.assert_allclose(out - np.outer(out @ u, u), rest, atol=1e-5)
    np.testing.assert_allclose(mean_ablate(h, u, 0.7, scale=0.0), h, atol=1e-6)


@pytest.fixture(scope="module")
def seqs(tiny):
    texts = ["dog -> foo\noak -> bar\ncat ->", "sparrow -> foo\nfern -> bar\nwren -> foo\nelm ->",
             "hammer -> bar\nrose -> foo\ntulip ->"]
    ids = [tiny.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    lab = (tiny.tokenizer.encode(" foo")[0], tiny.tokenizer.encode(" bar")[0])
    return ids, [lab] * len(ids), [len(s) - 1 for s in ids]


def test_scale_zero_changes_nothing(tiny, seqs):
    ids, labs, last = seqs
    u = random_directions(tiny.d_model, 1)[0]
    base = patched_label_logps(tiny, ids, labs, [[] for _ in ids])
    out = ablated_label_logps(tiny, ids, labs, last, 2, u, 0.3, scale=0.0, batch_size=2)
    np.testing.assert_allclose(out, base, atol=1e-5)


def test_ablation_equals_patching_in_the_ablated_state(tiny, seqs):
    """Ablating at (token, state) is the same as patching that state with the ablated vector."""
    ids, labs, last = seqs
    u = random_directions(tiny.d_model, 1, seed=3)[0]
    own = capture_states(tiny, ids, last)
    for state in (1, 2, tiny.n_layers):
        patched = patched_label_logps(
            tiny, ids, labs,
            [[Patch(last[i], state, mean_ablate(own[i, state][None], u, 0.5)[0])]
             for i in range(len(ids))])
        out = ablated_label_logps(tiny, ids, labs, last, state, u, 0.5, batch_size=2)
        np.testing.assert_allclose(out, patched, atol=1e-4)
    with pytest.raises(ValueError):
        ablated_label_logps(tiny, ids, labs, last, 0, u, 0.0)
    # per-prompt directions and reference means (one per label set in run_steering.py)
    U = random_directions(tiny.d_model, len(ids), seed=4)
    mp = np.array([0.1, -0.2, 0.3])
    patched = patched_label_logps(
        tiny, ids, labs,
        [[Patch(last[i], 2, mean_ablate(own[i, 2][None], U[i], mp[i])[0])]
         for i in range(len(ids))])
    np.testing.assert_allclose(ablated_label_logps(tiny, ids, labs, last, 2, U, mp,
                                                   batch_size=2), patched, atol=1e-4)
    with pytest.raises(ValueError):
        ablated_label_logps(tiny, ids, labs, last, 2, U[:2], mp[:2])


def test_run_steering_select_then_test_on_the_tiny_model(tiny, tmp_path, monkeypatch):
    """Plumbing of scripts/run_steering.py end to end (select on val, then test) with the tiny
    model standing in for Qwen, so a Modal run cannot fail on bookkeeping."""
    import importlib.util
    import json
    import sys

    import pandas as pd
    import yaml

    from icl_geometry import io
    from icl_geometry.tasks.prompts import PromptConfig, generate

    def relabel(rec, new):
        """A copy of a foo_bar prompt in a second label set (" red"/" blue": single GPT-2
        tokens, which " zip"/" zap" are not), so the per-label-set path is exercised."""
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
    from icl_geometry.tasks.prompts import load_domains

    doms = load_domains()
    doms["label_sets"] = doms["label_sets"] | {"red_blue": [" red", " blue"]}
    root = tmp_path / "results"
    root.mkdir()
    run_cls = io.Run

    class Run(run_cls):
        def __init__(self, config, run_id=None):
            super().__init__(config, root=root, run_id=run_id)

    monkeypatch.setattr(io, "Run", Run)
    spec = importlib.util.spec_from_file_location("run_steering",
                                                  io.REPO_ROOT / "scripts" / "run_steering.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "load_model", lambda name: tiny)
    monkeypatch.setattr(mod, "load_domains", lambda: doms)

    def run(argv):
        before = set(root.iterdir())
        monkeypatch.setattr(sys, "argv", ["x", *argv])
        mod.main()
        (out,) = list(set(root.iterdir()) - before)
        return out

    sel = run(["--mode", "select", "--model", "tiny", "--prompt-set", str(paths["val"]),
               "--states", "1-3", "--n-estimate", "200", "--n-select", "120",
               "--n-matched", "2", "--batch-size", "32"])
    s = json.loads((sel / "summary.json").read_text())
    assert s["selected_state"] in (1, 2, 3)
    t = pd.read_csv(sel / "selection.csv")
    assert list(t.state) == [1, 2, 3] and t.direction_norm.gt(0).all()
    np.testing.assert_allclose(t.matched_var, t.projection_var, rtol=1e-2)
    pool = t[t.passes_damage_check] if t.passes_damage_check.any() else t
    assert s["selected_state"] == pool.state[pool.reduction_beyond_matched.idxmax()]
    assert {"category_cosine", "none_drop_beyond_matched", "label_set_cosine"} <= set(t)
    npz = np.load(sel / "directions.npz")
    assert npz["directions"].shape[:2] == (3, len(npz["label_sets"]))
    assert np.abs((npz["directions"] * npz["category_directions"]).sum(-1)).max() < 1e-4

    theory = tmp_path / "theory"
    theory.mkdir()
    cats = ["bird", "tool", "fruit", "vehicle"]
    pd.DataFrame([{"a": a, "b": b, "m": 2, "layer": 1, "split": "test",
                   "theory_error": 0.1 * (i + j) / 6}
                  for i, a in enumerate(cats) for j, b in enumerate(cats) if a != b]
                 ).to_parquet(theory / "tasks.parquet")
    (theory / "summary.json").write_text(json.dumps({"selected_layer": 1}))
    (theory / "config.yaml").write_text(yaml.safe_dump(io.RunConfig(
        exp="exp1", model="tiny", prompt_set="p").to_dict()))
    out = run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["test"]),
               "--direction-from", str(sel), "--limit", "150", "--random-limit", "60",
               "--n-random", "1", "--n-matched", "2", "--n-boot", "50", "--batch-size", "32",
               "--theory", str(theory)])
    link = pd.read_csv(out / "theory_link.csv")
    assert list(link.condition) == ["unablated", "ablated"] and link.n_tasks.gt(0).all()
    c = pd.read_csv(out / "conditions.csv").set_index("condition")
    assert set(c.index) == {"unablated", "ablated", "matched_0", "matched_1", "random_0",
                            "category"}
    assert c.n["random_0"] <= 60 and c.n["matched_0"] == c.n["random_0"] == c.n["category"]
    np.testing.assert_allclose(c.projection_var[["matched_0", "matched_1"]],
                               c.projection_var["ablated"], rtol=1e-2)
    b = pd.read_csv(out / "beyond_matched.csv")
    assert list(b.metric) == ["order_effect", "accuracy_breaks", "accuracy_continues",
                              "accuracy_none", "accuracy"]
    assert (b.ci_low <= b.ci_high).all() and b.n.eq(c.n["matched_0"]).all()
    ch = pd.read_csv(out / "changes.csv")
    assert set(ch.condition) == set(c.index) - {"unablated"}
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["extra"]["splits"] == ["test"] and len(cfg["extra"]["prompt_set_hash"]) == 12
    with pytest.raises(SystemExit):  # a theory run of another model is refused up front
        bad = tmp_path / "theory_bad"
        bad.mkdir()
        for f in ("tasks.parquet", "summary.json"):
            (bad / f).write_bytes((theory / f).read_bytes())
        (bad / "config.yaml").write_text(yaml.safe_dump(io.RunConfig(
            exp="exp1", model="other/model", prompt_set="p").to_dict()))
        run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["test"]),
             "--direction-from", str(sel), "--limit", "150", "--theory", str(bad)])
    with pytest.raises(SystemExit):  # test mode refuses val prompts
        run(["--mode", "test", "--model", "tiny", "--prompt-set", str(paths["val"]),
             "--direction-from", str(sel)])
