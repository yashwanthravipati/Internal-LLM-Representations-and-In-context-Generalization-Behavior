"""Demo-order analysis (T-026) on hand-made and synthetic data with known answers."""

import numpy as np
import pandas as pd

from icl_geometry.analysis.exp1 import spearman_within, split_half_frame, split_half_reliability
from icl_geometry.analysis.order import (
    add_order_columns,
    cell_means_leave_pair_out,
    cv_predictions,
    design,
    order_adjusted,
    pair_type,
    pattern,
    pattern_answer,
)


def test_patterns_and_pattern_answers():
    assert [pattern(s) for s in ("0101", "1010", "0011", "1100", "0110", "1001")] == \
        ["alternating"] * 2 + ["blocked"] * 2 + ["other"] * 2
    # alternating continues with the opposite of the last label, blocked with the last label
    assert pattern_answer("1010") == "continues" and pattern_answer("0101") == "breaks"
    assert pattern_answer("0011") == "continues" and pattern_answer("1100") == "breaks"
    assert pattern_answer("0110") == "none"
    assert pattern("00001111") == "blocked" and pattern("00101101") == "other"


def test_pair_type():
    assert pair_type(["animal", "artifact"], related=False) == "animate vs inanimate"
    assert pair_type(["plant", "food"], related=False) == "other unrelated"
    assert pair_type(["animal", "person"], related=False) == "other unrelated"
    assert pair_type(["animal", "animal"], related=True) == "related"


def test_add_order_columns_codes_the_correct_label():
    demos = [{"label": " bar"}, {"label": " foo"}, {"label": " bar"}, {"label": " foo"}]
    df = pd.DataFrame({"demos": [demos, demos], "correct_label": [" foo", " bar"],
                       "category_pair": [["x", "y"], ["y", "x"]]})
    out = add_order_columns(df)
    assert list(out.seq) == ["0101", "1010"]
    assert list(out.pattern_answer) == ["breaks", "continues"]
    assert list(out.last_correct) == [1.0, 0.0]
    assert out.pair.nunique() == 1


def test_leave_pair_out_cell_means_match_brute_force():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"m": rng.choice([2, 4], 300), "seq": rng.choice(["a", "b", "c"], 300),
                       "pair": rng.choice(list("pqrst"), 300), "y": rng.normal(size=300)})
    got = cell_means_leave_pair_out(df, "y")
    for i in rng.choice(300, 25, replace=False):
        r = df.iloc[i]
        other = df[(df.m == r.m) & (df.seq == r.seq) & (df.pair != r.pair)]
        assert np.isclose(got[i], other.y.mean())


def synthetic(seed=0, n_cats=12, prompts=12, order_size=0.35, noise=0.1):
    """Tasks with a known difficulty; each prompt draws a random label order; the outcome is
    difficulty + an order effect (large for alternating 'breaks' prompts) + noise."""
    rng = np.random.default_rng(seed)
    seqs = ["0101", "1010", "0011", "1100", "0110", "1001"]
    effect = {"0101": order_size, "1010": -order_size, "1100": order_size / 2,
              "0011": -order_size / 2, "0110": 0.0, "1001": 0.0}
    rows = []
    for a in range(n_cats):
        for b in range(n_cats):
            if a == b:
                continue
            diff = rng.uniform(0.1, 0.4)
            for k in range(prompts):
                s = rng.choice(seqs)
                rows.append({"a": f"c{a}", "b": f"c{b}", "m": 2, "seq": s, "demo_set": k % 4,
                             "pair": "|".join(sorted((f"c{a}", f"c{b}"))), "difficulty": diff,
                             "err": diff + effect[s] + noise * rng.normal()})
    return pd.DataFrame(rows)


def test_order_adjustment_recovers_task_difficulty_and_reliability():
    df = synthetic()
    df["err_adj"] = order_adjusted(df, "err")
    t = df.groupby(["a", "b", "m"])[["err", "err_adj", "difficulty"]].mean().reset_index()
    raw = spearman_within(t, "difficulty", "err")
    adj = spearman_within(t, "difficulty", "err_adj")
    assert adj > raw + 0.1 and adj > 0.85
    assert split_half_frame(df, "err_adj")["reliability"] > \
        split_half_frame(df, "err")["reliability"]
    # the adjustment keeps the scale: same mean as the raw measure
    assert np.isclose(df.err_adj.mean(), df.err.mean(), atol=0.01)


def test_split_half_frame_matches_split_half_reliability():
    df = synthetic(n_cats=6)
    df["prompt_id"] = np.arange(len(df)).astype(str)
    df["margin"] = -df.err
    df["correct"] = df.err < 0.25
    df["query_attrs"] = [{"category": a} for a in df.a]
    df["category_pair"] = [[a, b] for a, b in zip(df.a, df.b, strict=True)]
    prompts = df[["prompt_id", "query_attrs", "category_pair", "m", "demo_set"]]
    beh = df[["prompt_id", "margin", "correct"]]
    merged = df.assign(soft_error=1 / (1 + np.exp(df.margin)))
    assert split_half_reliability(prompts, beh, "soft_error") == \
        split_half_frame(merged, "soft_error")


def test_cv_predictions_split_by_pair_and_rank_feature_sets():
    df = synthetic(n_cats=10)
    rng = np.random.default_rng(1)
    df["correct_label"] = rng.choice([" foo", " bar"], len(df))
    df["pattern"] = df.seq.map(pattern)
    df["geo"] = rng.normal(size=len(df))
    # outcome: geometry plus a planted order effect, with no label prior
    df["y"] = 2 * df.geo - 3 * (df.seq == "1010") + 3 * (df.seq == "0101") + \
        0.3 * rng.normal(size=len(df))
    sets = design(df, ["geo"])
    pred = cv_predictions(df, "y", sets, n_folds=5)
    r2 = {k: 1 - ((df.y - pred[k]) ** 2).mean() / df.y.var(ddof=0) for k in sets}
    assert r2["order + geometry"] > max(r2["order"], r2["geometry"]) + 0.2
    assert r2["order + geometry"] > 0.95 and r2["base"] < 0.05


def test_pattern_effect_detects_a_planted_effect_and_not_a_null():
    from icl_geometry.analysis.order import pattern_effect

    rng = np.random.default_rng(0)
    rows = []
    for t in range(60):
        base = rng.uniform(0.3, 0.9)  # task difficulty varies
        for k in range(16):
            pa = ["continues", "breaks", "none"][k % 3]
            rows.append({"a": f"a{t}", "b": "b", "m": 2, "pattern_answer": pa, "base": base})
    df = pd.DataFrame(rows)
    df["correct"] = rng.random(len(df)) < df.base + 0.2 * (df.pattern_answer == "continues")
    eff = pattern_effect(df, 2, n_perm=500)
    assert 0.1 < eff["difference"] < 0.3 and eff["p_one_sided"] < 0.01
    df["correct"] = rng.random(len(df)) < df.base
    null = pattern_effect(df, 2, n_perm=500)
    assert null["p_one_sided"] > 0.01 and abs(null["difference"]) < 0.08
