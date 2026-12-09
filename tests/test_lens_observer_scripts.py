"""scripts/run_exp1_lens_observer.py and scripts/run_exp1_order_size.py (D-038): the signals,
the readout alignment, the summaries and the leave-one-order-out fits."""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from icl_geometry import io
from icl_geometry.analysis import lens_profile as lp
from icl_geometry.analysis import observer as ob

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, io.REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lo = _load("run_exp1_lens_observer")
osz = _load("run_exp1_order_size")
ro = _load("run_exp1_observer")


def frame(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(["F", "S"], 8)) for _ in range(n)]
    df = pd.DataFrame({"seq": seqs, "m": 4, "label_set": rng.choice(["foo_bar", "zip_zap"], n),
                       "sign": rng.choice([-1.0, 1.0], n), "llr": rng.normal(300, 250, n),
                       "proto": rng.normal(0.3, 0.5, n)})
    sp = ob.fit_sequence_prior(df.seq, df.label_set, rng.normal(0, 1, n),
                               alphas=np.array([0.5, 1.0]))
    return df, {"sequence_prior": sp, "k": 0.012}


def test_sequence_signal_is_the_signed_prior_without_label_set_intercepts():
    df, spec = frame()
    f = ro.features(df, spec)
    Q = ro.sequence_signal(f, spec)
    sp = spec["sequence_prior"]
    intercept = np.where(df.label_set == sp["sets"][0], sp["coef"][2], sp["coef"][3])
    assert np.allclose(Q, df.sign * (f["prior_first"] - intercept))
    Q2, E = lo.signals(df, spec)
    assert np.allclose(Q2, Q) and np.allclose(E, 0.012 * df.llr)


def test_readout_matrix_follows_the_prompt_order(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    d = tmp_path / "r"
    d.mkdir()
    ids = [f"p{i}" for i in range(5)]
    long = pd.DataFrame([{"prompt_id": p, "layer": layer, "readout_margin": i * 10 + layer}
                         for i, p in enumerate(ids) for layer in range(3)])
    long.sample(frac=1, random_state=0).to_parquet(d / "readout.parquet")
    (d / "summary.json").write_text('{"n_layers": 4}')
    Y, layers, summ = lo.readout_matrix("r", pd.Series(["p3", "p0", "p4"]))
    assert layers == [0, 1, 2] and summ["n_layers"] == 4
    assert np.array_equal(Y[:, 0], [30, 0, 40]) and np.array_equal(Y[:, 2], [32, 2, 42])
    with pytest.raises(SystemExit):
        lo.readout_matrix("r", pd.Series(["p9"]))


def test_summaries_on_a_planted_crossover():
    """Evidence alone in layers 2-3, prior from layer 4 on: onsets, crossover, window."""
    rng = np.random.default_rng(1)
    n = 12000
    cats = [f"c{i}" for i in range(10)]
    a = rng.choice(cats, n)
    b = np.array([rng.choice([c for c in cats if c != x]) for x in a])
    labels = rng.choice([" foo", " bar"], n)
    Q, E = rng.normal(0, 1, n), rng.normal(0, 1, n)
    cols = []
    for layer in range(6):
        wq = 0.0 if layer < 4 else 1.0
        we = 0.0 if layer < 2 else 0.4
        cols.append(wq * Q + we * E + rng.normal(0, 1, n))
    Y = np.column_stack(cols + cols + [Q + 0.4 * E + rng.normal(0, 0.5, n)])
    columns = ([("J-lens", i) for i in range(6)] + [("logit lens", i) for i in range(6)]
               + [("output", 6)])
    codes, ta, tb, cs = lp.task_codes(a, b)
    Z, k = lp.design_matrix(labels, Q, E, Y)
    grams = lp.task_grams(Z, codes, len(ta))
    est = lp.profile_from_gram(grams.sum(0), k)
    draws = lp.bootstrap_profiles(grams, lp.category_weights(ta, tb, len(cs), 200), k)
    s = lo.summarise(est, draws, columns, window=(2, 3))
    j = s["J-lens"]
    assert j["evidence_onset_layer"] == 2 and j["prior_onset_layer"] == 4
    assert j["crossover_layer"] == 4 and j["evidence_leads_layers"] == [2, 3]
    assert j["crossover_point"] == 4 and j["crossover_point_bootstrap"]["median"] == 4
    assert j["evidence_sustained_onset_layer"] == 2 and j["prior_sustained_onset_layer"] == 4
    assert j["window_mean_D"]["ci_high"] < 0 < j["window_mean_e_E"]["ci_low"]
    assert abs(s["window_jlens_minus_logit_e_E"]["estimate"]) < 1e-12  # identical lenses
    assert s["output"]["D"]["estimate"] > 0
    with pytest.raises(SystemExit):
        lo.summarise(est, draws, columns, window=(2, 9))  # layer 9 is not a lens layer


def test_json_safe_writes_strict_json():
    import json
    out = json.dumps(lo.json_safe({"a": float("nan"), "b": [np.float64(1.5), np.inf],
                                   "c": np.int64(3), "d": (1, None)}), allow_nan=False)
    assert json.loads(out) == {"a": None, "b": [1.5, None], "c": 3, "d": [1, None]}


def test_leave_one_group_out_never_sees_the_held_out_group():
    """Flipping a group's outcomes must not change that group's own prediction."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 400)
    X = np.column_stack([rng.normal(0, 1, len(groups)), np.ones(len(groups))])
    y = (rng.random(len(groups)) < expit(X @ [1.0, 0.3])).astype(float)

    def run(yy):
        return osz.leave_one_group_out(lambda tr: ob.fit_logistic(X[tr], yy[tr]),
                                       lambda prm, te: expit(X[te] @ prm), groups)
    p = run(y)
    y2 = y.copy()
    y2[groups == 2] = 1 - y2[groups == 2]
    p2 = run(y2)
    assert np.allclose(p[groups == 2], p2[groups == 2])
    assert not np.allclose(p[groups == 0], p2[groups == 0])


def test_fit_logistic_with_an_offset_recovers_the_free_weights():
    rng = np.random.default_rng(2)
    n = 40000
    x, off = rng.normal(0, 1, n), rng.normal(0, 1.5, n)
    X = np.column_stack([x, np.ones(n)])
    y = rng.random(n) < expit(off + 0.8 * x - 0.4)
    assert np.allclose(ob.fit_logistic(X, y, off), [0.8, -0.4], atol=0.05)
    assert np.allclose(ob.fit_logistic(X, y), ob.fit_logistic(X, y, np.zeros(n)))


def test_loo_linear_and_order_metrics():
    x = np.arange(10.0)
    y = 2 * x + 1
    assert np.allclose(osz.loo_linear(x, y), y)
    m = osz.order_metrics(np.array([0.5, 0.6, 0.7]), np.array([0.4, 0.6, 0.8]))
    assert m["calibration_slope"] == pytest.approx(2.0)
    assert m["pearson"] == pytest.approx(1.0) and m["mae"] == pytest.approx(0.2 / 3)


def test_order_models_offsets_reproduce_the_frozen_observer():
    """The primary model with the frozen prior weight in place of a refit would reproduce the
    frozen logit only through the evidence and label terms; check its offset is exactly those
    terms, and that `frozen + level` with a zero intercept is the frozen observer."""
    df, spec = frame()
    f = ro.features(df, spec)
    w = np.array([1.5, 0.2, 2.0, -1.0, 0.1, 0.3, -0.5, 0.2, 0.3, 1.2])
    y = np.ones(len(df))
    models = osz.logistic_models(f, y, w, spec)
    X, off = models["frozen + level"]
    assert np.allclose(off, ro.design("bayesian", f) @ w) and X.shape == (len(df), 1)
    X, off = models[osz.PRIMARY]
    assert np.allclose(off, 0.3 * f["E"] - 0.5 * f["s"] + 0.2 * f["sz"])
    assert np.allclose(X[:, 0], ro.sequence_signal(f, spec)) and np.all(X[:, 1] == 1)


ov2 = _load("run_exp1_observer_v2")
oc = _load("run_exp1_order_choice")


def test_order_choice_masks_pick_by_predicted_lean_and_the_guess():
    seqs = ["A", "B", "C", "D"]
    lean = pd.Series([0.1, -2.0, 1.5, -0.05], index=seqs)
    df = pd.DataFrame({"seq": np.repeat(seqs, 4), "sign": np.tile([1.0, -1.0], 8),
                       "llr": np.tile([5.0, 5.0, -5.0, -5.0], 4)})
    m = oc.strategies(df, lean, k=2)
    assert set(df.seq[m["2 most neutral orders"]]) == {"A", "D"}
    assert set(df.seq[m["2 most biased orders"]]) == {"B", "C"}
    assert set(df.seq[m["single most neutral order"]]) == {"D"}
    # guess = first word where sign * llr > 0 -> the order leaning most to it (C), else B
    guess_first = (df.sign * df.llr) > 0
    chosen = df[m["evidence-aligned order"]]
    assert all(chosen.seq[guess_first[chosen.index]] == "C")
    assert all(chosen.seq[~guess_first[chosen.index]] == "B")
    assert m["all 70 orders"].all()
    w = np.ones(len(df))
    acc = oc.weighted_means(np.arange(len(df)) % 2, {"x": df.seq.eq("A").to_numpy()}, w)
    assert acc["x"] == pytest.approx(0.5)


def test_v2_bias_map_and_paired_interval_with_a_constant_baseline():
    v2 = {"bias_slope": 2.0, "bias_intercept": -1.0}
    assert np.allclose(oc.predicted_lean(pd.Series([0.0, 1.0]), "v2", v2), [-1.0, 1.0])
    assert np.allclose(oc.predicted_lean(pd.Series([0.3]), "v1", None), [0.3])
    rng = np.random.default_rng(0)
    obs = rng.normal(0, 1, 70)
    good, const = obs + rng.normal(0, 0.2, 70), np.zeros(70)
    lo, hi = ov2.paired_order_ci(good, const, obs, lambda p, o: np.mean(np.abs(p - o)), 300)
    assert hi < 0  # the informative prediction beats the constant
    lo, hi = ov2.paired_order_ci(good, good, obs, lambda p, o: np.mean(np.abs(p - o)), 50)
    assert lo == hi == 0


def test_v2_logit_is_the_primary_order_size_model():
    df, spec = frame()
    spec = spec | {"params": {"bayesian": [1.5, 0.2, 2.0, -1.0, 0.1, 0.3, -0.5, 0.2, 0.3, 1.2]}}
    f = ro.features(df, spec)
    v2 = {"w_Q": 2.5, "intercept": 0.7}
    z = ov2.v2_logit(f, spec, v2)
    Q = ro.sequence_signal(f, spec)
    assert np.allclose(z, 2.5 * Q + 0.7 + 0.3 * f["E"] - 0.5 * f["s"] + 0.2 * f["sz"])


dbm = _load("run_exp1_dbm_params")


def test_dbm_grid_r2_from_group_sums_matches_a_per_prompt_fit():
    rng = np.random.default_rng(3)
    n = 3000
    seqs = ["".join(rng.choice(["F", "S"], 8)) for _ in range(12)]
    df = pd.DataFrame({"seq": rng.choice(seqs, n), "label_set": rng.choice(["a", "b"], n)})
    F = ob.sequence_prior_features(df.seq, 0.6, 0.2)
    y = 0.8 * F[:, 0] + 3.0 * F[:, 1] + (df.label_set == "b") * 0.4 + rng.normal(0, 1, n)
    g, codes = dbm.group_frame(df, "y")
    order = sorted(set(g.seq))
    ft = {a: ob.sequence_prior_features(order, a, a) for a in (0.2, 0.6)}
    feats = {a: v[[order.index(s) for s in g.seq]] for a, v in ft.items()}
    old = dbm.GRID
    try:
        dbm.GRID = np.array([0.2, 0.6])
        R = dbm.r2_grid(g, np.bincount(codes, y), np.bincount(codes, y * y),
                        np.bincount(codes), feats)
    finally:
        dbm.GRID = old
    for i, at in enumerate((0.2, 0.6)):
        for j, al in enumerate((0.2, 0.6)):
            Fx = ob.sequence_prior_features(df.seq, at, al)
            X = np.column_stack([Fx, (df.label_set == "a"), (df.label_set == "b")]).astype(float)
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            direct = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
            assert R[i, j] == pytest.approx(direct, abs=1e-9)
    assert dbm.memory(1.0) == float("inf") and dbm.memory(0.75) == pytest.approx(4.0)
