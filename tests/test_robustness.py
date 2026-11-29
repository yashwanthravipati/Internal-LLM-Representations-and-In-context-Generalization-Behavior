import numpy as np
import pandas as pd
import pytest

from icl_geometry.analysis import robustness as rb


@pytest.mark.parametrize("args, expected", [
    ((0.3, 0.1, 0.5, 0.0, 1), "holds"),
    ((0.3, -0.1, 0.5, 0.0, 1), "weakens"),
    ((-0.3, -0.5, -0.1, 0.0, 1), "fails"),
    ((-0.3, -0.5, 0.1, 0.0, 1), "weakens"),
    ((0.4, 0.3, 0.45, 0.5, -1), "holds"),
    ((0.5, 0.4, 0.6, 0.5, 1), "weakens"),
    ((np.nan, 0.1, 0.5, 0.0, 1), "n/a"),
])
def test_classify_cell(args, expected):
    assert rb.classify_cell(*args) == expected


def test_classify_cell_min_n():
    assert rb.classify_cell(0.3, 0.1, 0.5, 0.0, 1, n=5, min_n=10) == "n/a"


def synthetic_exp2(seed=0, n_per_cell=10, d=40, gain=3.0):
    """One domain, cued attribute A (axis 0), uncued B (axis 1). Main-condition prompts with
    label_map 0 move the query toward its A class by `gain`; label_map 1 and the random-label
    control do not. Correctness on incongruent main prompts follows the shift for map 0 and is
    a coin flip for map 1."""
    rng = np.random.default_rng(seed)
    a = np.repeat([0, 0, 1, 1], n_per_cell)
    b = np.tile(np.repeat([0, 1], n_per_cell), 2)
    neutral = rng.standard_normal((len(a), d))
    neutral[:, 0] += 2 * (a - 0.5)
    neutral[:, 1] += 2 * (b - 0.5)
    split = np.where(np.arange(len(a)) % 2 == 0, "val", "test")
    rows, X, Xn = [], [], []
    for i in range(len(a)):
        for cond in ("main", "random_label"):
            for lm in (0, 1):
                for order in range(3):
                    shift = rng.normal(gain, 1.0) if (cond == "main" and lm == 0) else 0.0
                    v = neutral[i] + 0.3 * rng.standard_normal(d)
                    v[0] += shift * (a[i] - 0.5)
                    if lm == 0:
                        correct = shift + rng.normal(0, 0.5) > gain
                    else:
                        correct = rng.random() < 0.5
                    rows.append({"prompt_id": f"{i}-{cond}-{lm}-{order}", "domain": "d",
                                 "cued_attr": "A", "uncued_attr": "B", "m": 4,
                                 "condition": cond, "label_map": lm, "order": order,
                                 "query_item": f"item{i}",
                                 "query_attrs": {"A": int(a[i]), "B": int(b[i])},
                                 "congruent": bool(a[i] == b[i]), "correct": bool(correct),
                                 "cued_value": int(a[i]), "split": split[i]})
                    X.append(v)
                    Xn.append(neutral[i])
    return pd.DataFrame(rows), np.array(X), np.array(Xn)


def test_h2_permutation_null_vs_planted():
    df, X, _ = synthetic_exp2()
    obs = rb.h2_claims(X, df)["h2_delta_snr_cued"]
    null = rb.delta_snr_permutation_null(X, df, n_perm=30, seed=0)
    assert obs > np.percentile(null, 95)


def test_group_span_reduction_is_exact():
    # d (300) larger than a group's rows (192), so the reduction really drops dimensions
    df, X, _ = synthetic_exp2(n_per_cell=4, d=300)
    Xr = rb.reduce_to_group_spans(X, df)
    assert Xr.shape == (len(df), 192)
    full, red = rb.h2_claims(X, df), rb.h2_claims(Xr, df)
    for k in rb.H2_CLAIMS:
        assert np.isclose(full[k], red[k], rtol=1e-8, atol=1e-10)
    idx = np.random.default_rng(3).choice(len(df), len(df))  # a resample of rows
    a = rb.h2_claims(X[idx], df.iloc[idx].reset_index(drop=True))
    b = rb.h2_claims(Xr[idx], df.iloc[idx].reset_index(drop=True))
    assert np.isclose(a["h2_delta_snr_cued"], b["h2_delta_snr_cued"], rtol=1e-8)


def test_h2_window_planted_effect_and_null():
    df, X, _ = synthetic_exp2()
    # two "layers": the planted shift, and the same states with extra noise
    Xs = [X, X + 0.1 * np.random.default_rng(1).standard_normal(X.shape)]
    t = rb.h2_window(Xs, df, n_boot=40, n_perm=40, n_jobs=1).set_index("claim")
    for claim in ("h2_delta_snr_cued", "h2_selectivity"):  # cued attribute shifts, uncued not
        r = t.loc[claim]
        assert r.ci_low > 0 and r.estimate > r.null_95 and r.perm_p < 0.05
    assert np.isclose(t.loc["h2_delta_snr_cued", "estimate"],
                      np.mean([rb.h2_claims(x, df)["h2_delta_snr_cued"] for x in Xs]))
    # no effect: main and control drawn alike
    df0, X0, _ = synthetic_exp2(gain=0.0)
    t0 = rb.h2_window([X0], df0, n_boot=40, n_perm=40, n_jobs=1).set_index("claim")
    assert t0.loc["h2_delta_snr_cued", "ci_low"] < 0 < t0.loc["h2_delta_snr_cued", "ci_high"]
    assert t0.loc["h2_delta_snr_cued", "perm_p"] > 0.05


def test_robustness_table_planted_label_map_effect():
    df, X, Xn = synthetic_exp2()
    fit, ev = (df.split == "val").to_numpy(), (df.split == "test").to_numpy()
    def tr(X_ref):  # fitted per layer inside the table
        return rb.transform_variants(X_ref, k_drop=2)
    t = rb.robustness_table(df, X, X, Xn, fit, ev, transforms=tr, n_boot=100, min_n=8,
                            X_dec=[X], n_blocks=10)
    cell = t.set_index(["claim", "variation", "level"]).cell
    assert cell["h2_delta_snr_cued", "all", "all"] == "holds"
    assert cell["h2_decision_selectivity", "all", "all"] == "holds"
    assert cell["h2_delta_snr_cued", "label_map", "0"] == "holds"
    assert cell["h2_delta_snr_cued", "label_map", "1"] == "weakens"
    assert cell["h3_shift_auroc", "label_map", "0"] == "holds"
    assert cell["h3_shift_auroc", "label_map", "1"] == "weakens"
    est = t.set_index(["claim", "variation", "level"]).estimate
    for claim in rb.CLAIMS:  # the identity transform reproduces the full-data row
        assert np.isclose(est[claim, "transform", "raw"], est[claim, "all", "all"])
    assert est["h2_delta_snr_cued", "transform", "standardized"] > 0
    # deterministic
    t2 = rb.robustness_table(df, X, X, Xn, fit, ev, transforms=tr, n_boot=100, min_n=8,
                             X_dec=[X], n_blocks=10)
    pd.testing.assert_frame_equal(t, t2)
    wide = rb.pivot_cells(t)
    assert set(wide.index) == set(rb.CLAIMS)


def test_h2_window_same_result_with_parallel_batches():
    df, X, _ = synthetic_exp2(n_per_cell=4, d=60)
    one = rb.h2_window([X], df, n_boot=20, n_perm=20, n_jobs=1)
    two = rb.h2_window([X], df, n_boot=20, n_perm=20, n_jobs=3)
    pd.testing.assert_frame_equal(one, two)


def label_driven_states(seed=0, attribute_beyond_label=0.0):
    """Main-condition states carry the model's predicted label (which equals the cued value on
    90% of prompts); the control's labels are unrelated to the attributes. Optionally the
    main states also carry the cued attribute itself, independent of the label."""
    df, _, _ = synthetic_exp2(n_per_cell=8, d=30, seed=seed)
    rng = np.random.default_rng(seed + 1)
    main = (df.condition == "main").to_numpy()
    cued = df.cued_value.to_numpy()
    pred = np.where(main, np.where(rng.random(len(df)) < 0.9, cued, 1 - cued),
                    rng.integers(0, 2, len(df)))
    X = rng.standard_normal((len(df), 30))
    X[:, 5] += 3.0 * (pred - 0.5)
    X[:, 0] += attribute_beyond_label * main * (cued - 0.5)
    return df.assign(pred_label=pred), X


def test_residualizing_on_the_predicted_label_removes_a_label_only_effect():
    df, X = label_driven_states()
    raw = rb.h2_window([X], df, n_boot=30, n_perm=40, n_jobs=1).set_index("claim")
    res = rb.h2_window([X], df, n_boot=30, n_perm=40, n_jobs=1,
                       residualize="pred_label").set_index("claim")
    assert raw.loc["h2_delta_snr_cued", "perm_p"] < 0.05  # the label makes the cued value separable
    assert res.loc["h2_delta_snr_cued", "perm_p"] > 0.05  # ... and nothing is left beyond it


def test_residualizing_keeps_an_attribute_effect_beyond_the_label():
    df, X = label_driven_states(attribute_beyond_label=3.0)
    res = rb.h2_window([X], df, n_boot=30, n_perm=40, n_jobs=1,
                       residualize="pred_label").set_index("claim")
    assert res.loc["h2_delta_snr_cued", "perm_p"] < 0.05


def test_residualize_within():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0]])
    out = rb.residualize_within(X, np.array([0, 0, 1]))
    assert np.allclose(out, [[-1, -1], [1, 1], [0, 0]])



def test_h2_window_jackknife_intervals_and_equivalence():
    """T-036: jackknife CIs over query items, and the D-023 P4 equivalence test."""
    df, X, _ = synthetic_exp2()
    t = rb.h2_window([X], df, n_boot=20, n_perm=20, n_jobs=1).set_index("claim")
    r = t.loc["h2_delta_snr_cued"]
    assert r.n_jack == df.query_item.nunique() and r.jack_se > 0
    assert r.jack_ci_low < r.estimate < r.jack_ci_high and r.jack_ci_low > 0  # planted shift
    assert np.isnan(r.tost_p)  # no margin given
    # no effect: equivalent within a generous margin, not within a tiny one
    df0, X0, _ = synthetic_exp2(gain=0.0)
    wide = rb.h2_window([X0], df0, n_boot=20, n_perm=20, n_jobs=1,
                        equivalence_delta=1.0).set_index("claim")
    tight = rb.h2_window([X0], df0, n_boot=20, n_perm=20, n_jobs=1,
                         equivalence_delta=1e-6).set_index("claim")
    assert wide.loc["h2_delta_snr_cued", "tost_p"] < 0.05
    assert tight.loc["h2_delta_snr_cued", "tost_p"] > 0.4
    assert np.isnan(wide.loc["h2_selectivity", "tost_p"])  # only ΔSNR_cued gets the test


def test_twin_pairs_match_each_main_prompt_with_its_control():
    df, _, _ = synthetic_exp2()
    pairs = rb.twin_pairs(df)
    assert len(pairs) == (df.condition == "main").sum()
    a, b = df.iloc[pairs[:, 0]], df.iloc[pairs[:, 1]]
    assert (a.condition == "main").all() and (b.condition == "random_label").all()
    for c in ("query_item", "label_map", "order"):
        assert (a[c].to_numpy() == b[c].to_numpy()).all()
    with pytest.raises(ValueError):
        rb.twin_pairs(df.drop(columns=["order"]))  # three orders per key: not twins


def test_twin_null_keeps_the_pairing_the_statistic_has():
    """Review B1: with strong item effects shared by twins and no condition effect, the
    within-group shuffle mixes item effects into the null and makes it wider than the
    statistic's real spread; the twin swap does not."""
    rng = np.random.default_rng(0)
    n, d = 24, 20
    a, b = np.repeat([0, 1], n // 2), np.tile([0, 1], n // 2)
    items = 3.0 * rng.standard_normal((n, d))
    items[:, 0] += a
    rows, X = [], []
    for i in range(n):
        for cond in ("main", "random_label"):
            rows.append({"domain": "d", "cued_attr": "A", "uncued_attr": "B", "m": 4,
                         "condition": cond, "query_item": f"i{i}",
                         "query_attrs": {"A": int(a[i]), "B": int(b[i])}})
            X.append(items[i] + 0.2 * rng.standard_normal(d))
    df, X = pd.DataFrame(rows), np.array(X)
    twin = rb.delta_snr_permutation_null(X, df, n_perm=200, null="twin")
    group = rb.delta_snr_permutation_null(X, df, n_perm=200, null="group")
    assert np.std(group) > 2 * np.std(twin)


def test_h2_jackknife_matches_the_window_statistic_and_covers_it():
    df, X, _ = synthetic_exp2()
    Xs = [X, X + 0.1 * np.random.default_rng(1).standard_normal(X.shape)]
    jk = rb.h2_jackknife(Xs, df, n_blocks=None).set_index("claim")
    w = rb.h2_window(Xs, df, n_boot=0, n_perm=0, n_jobs=1).set_index("claim")
    for k in ("h2_delta_snr_cued", "h2_selectivity"):  # leave-one-item-out = h2_window's
        assert np.isclose(jk.loc[k, "estimate"], w.loc[k, "estimate"])
        assert np.isclose(jk.loc[k, "ci_low"], w.loc[k, "jack_ci_low"])
    blocks = rb.h2_jackknife(Xs, df, n_blocks=10).set_index("claim")
    r = blocks.loc["h2_delta_snr_cued"]
    assert r.ci_low < r.estimate < r.ci_high and r.ci_low > 0  # planted shift


def test_transforms_are_fitted_on_each_layer():
    """Second review: the D-012 transforms must be fitted on the layer they are applied to."""
    df, X, Xn = synthetic_exp2()
    fit, ev = (df.split == "val").to_numpy(), (df.split == "test").to_numpy()
    seen = []

    def tr(X_ref):
        seen.append(float(np.abs(X_ref).mean()))
        return {"standardized": rb.transform_variants(X_ref)["standardized"]}

    X2 = 10 * X  # a second "layer" on another scale
    rb.robustness_table(df, [X, X2], X, Xn, fit, ev, transforms=tr, n_boot=20, min_n=8,
                        variation_cols=(), n_blocks=5)
    main = fit & (df.condition == "main").to_numpy()
    assert np.isclose(sorted(seen)[-1], np.abs(X2[main]).mean())  # X2 got its own fit
    assert any(np.isclose(v, np.abs(X[main]).mean()) for v in seen)
