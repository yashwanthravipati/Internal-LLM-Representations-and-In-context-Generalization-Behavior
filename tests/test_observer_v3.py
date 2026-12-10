"""scripts/run_exp1_observer_v3.py helpers (D-041), on synthetic data."""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from icl_geometry import io


@pytest.fixture(scope="module")
def v3():
    sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_exp1_observer_v3", io.REPO_ROOT / "scripts" / "run_exp1_observer_v3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_item_leans_sign_toward_the_first_word(v3, tmp_path, monkeypatch):
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    run = tmp_path / "nd"
    run.mkdir()
    io.write_jsonl([{"prompt_id": "p0", "query_item": "dog", "correct_label": " foo",
                     "label_set": "foo_bar"},
                    {"prompt_id": "p1", "query_item": "oak", "correct_label": " bar",
                     "label_set": "foo_bar"},
                    {"prompt_id": "p2", "query_item": "oak", "correct_label": " foo",
                     "label_set": "foo_bar"}], tmp_path / "p.jsonl")
    (run / "config.yaml").write_text(yaml.safe_dump(io.RunConfig(
        exp="nodemo", model="m", prompt_set="p.jsonl").to_dict()))
    pd.DataFrame({"prompt_id": ["p0", "p1", "p2"], "margin": [1.0, 2.0, 1.0]}).to_parquet(
        run / "behavior.parquet")
    lean = v3.item_leans("nd")
    # dog: correct " foo", margin +1 -> lean toward foo +1; oak: -2 (correct bar) and +1 -> -0.5
    assert lean["dog"] == pytest.approx(1.0) and lean["oak"] == pytest.approx(-0.5)


def test_lean_features_and_missing_items(v3):
    lean = pd.Series({"dog": 1.0, "cat": 0.5, "oak": -2.0})
    df = pd.DataFrame({"query_item": ["dog", "oak"], "sign": [1.0, -1.0],
                       "demos": [[{"item": "cat"}, {"item": "oak"}],
                                 [{"item": "dog"}, {"item": "cat"}]]})
    q, d = v3.lean_features(df, lean)
    np.testing.assert_allclose(q, [1.0, 2.0])  # oak leans to bar = toward its correct label
    np.testing.assert_allclose(d, [-1.5, -1.5])
    with pytest.raises(SystemExit):
        v3.lean_features(df.assign(query_item=["dog", "elm"]), lean)


def test_gain_ci_covers_the_mean(v3):
    rng = np.random.default_rng(0)
    cats = [f"c{i}" for i in range(6)]
    a = rng.choice(cats, 3000)
    b = np.array([rng.choice([c for c in cats if c != x]) for x in a])
    df = pd.DataFrame({"a": a, "b": b})
    g = v3.gain_ci(df, rng.normal(0.01, 0.05, 3000), 300)
    assert g["ci_low"] < g["gain"] < g["ci_high"] and g["n_prompts"] == 3000
    assert g["ci_low"] > 0  # a clear positive gain is detected


def test_leaky_prototype_and_exemplar(v3):
    rng = np.random.default_rng(3)
    R = rng.normal(0, 1, (10, 5))
    pos = {f"i{k}": k for k in range(10)}
    demos = [[{"item": "i0", "category": "A"}, {"item": "i1", "category": "B"},
              {"item": "i2", "category": "A"}, {"item": "i3", "category": "B"}]]
    df = pd.DataFrame({"m": [2], "demos": demos, "a": ["A"], "query_item": ["i4"]})
    geo = v3.demo_geometry(df, R, pos)
    x, ma, mb = R[4], R[[0, 2]].mean(0), R[[1, 3]].mean(0)
    want = (ma - mb) @ x - (ma @ ma - mb @ mb) / 2  # the Euclidean prototype margin
    assert v3.leaky_prototype(1, geo, 1.0)[0] == pytest.approx(want)
    # with a strong leak only the last demo of each class counts (i2 for A, i3 for B)
    lw = v3.leaky_prototype(1, geo, 1e-6)[0]
    assert lw == pytest.approx((R[2] - R[3]) @ x - (R[2] @ R[2] - R[3] @ R[3]) / 2, rel=1e-3)
    # exemplar: a query on top of a class-A demo is pulled to A
    R2 = R.copy()
    R2[4] = R2[0]
    e = v3.exemplar(1, v3.demo_geometry(df, R2, pos), 4.0, 1.0)[0]
    assert e > 0
