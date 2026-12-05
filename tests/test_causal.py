"""Pairing and summary helpers of the causal tests (T-044)."""

import numpy as np
import pandas as pd

from icl_geometry.analysis.causal import (
    bootstrap_mean,
    exp1_order_pairs,
    exp2_pairs,
    group_bootstrap,
    paired_change_ci,
    recovery,
    recovery_ci,
)
from icl_geometry.tasks.prompts import PromptConfig, generate


def exp2_set(conditions):
    cfg = PromptConfig(name="t", experiment="exp2", split="val", m=[2, 4], domains=["numbers"],
                       label_sets=["foo_bar"], n_demo_sets=1, n_orders=1, n_queries_per_cell=-1,
                       conditions=conditions)
    return pd.DataFrame(generate(cfg))


def test_exp2_pairs_find_twins_and_same_demo_other_cue_prompts():
    p = exp2_set(["main", "random_label", "swapped_cue"])
    pairs = exp2_pairs(p)
    byid = p.set_index("prompt_id")
    assert set(pairs.source) == {"shuffled", "other_cue"}
    for r in pairs.itertuples():
        t, s = byid.loc[r.target_id], byid.loc[r.source_id]
        assert t.condition == "main" and not t.congruent and t.query_item == s.query_item
        assert [d["item"] for d in s.demos] == [d["item"] for d in t.demos]  # same demos, order
        if r.source == "shuffled":
            assert s.condition == "random_label" and s.cued_attr == t.cued_attr
        else:  # review C2: only the cue differs
            assert s.condition == "swapped_cue" and s.cued_attr == t.uncued_attr
            assert s.correct_label == t.incorrect_label  # incongruent: the rules disagree
    # every incongruent main target gets both sources
    n_targets = ((p.condition == "main") & ~p.congruent.astype(bool)).sum()
    assert (pairs.source == "shuffled").sum() == (pairs.source == "other_cue").sum() == n_targets


def test_swapped_cue_prompts_are_valid_main_prompts_of_the_other_cue():
    """Labels follow the other attribute, each label gets m demos balanced on the first
    attribute, and the generator's other conditions are unchanged by adding it."""
    p = exp2_set(["main", "random_label", "swapped_cue"])
    for r in p[p.condition == "swapped_cue"].itertuples():
        by_label = {}
        for d in r.demos:
            by_label.setdefault(d["label"], []).append(d)
        assert len(by_label) == 2 and all(len(v) == r.m for v in by_label.values())
        for ds in by_label.values():
            assert len({d[r.cued_attr] for d in ds}) == 1  # one value of the rule attribute
            assert sorted(d[r.uncued_attr] for d in ds).count(ds[0][r.uncued_attr]) == r.m // 2
        rule_value = r.query_attrs[r.cued_attr]
        assert by_label[r.correct_label][0][r.cued_attr] == rule_value
    old = exp2_set(["main", "random_label"])
    new = p[p.condition != "swapped_cue"].drop(columns="prompt_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(old.drop(columns="prompt_id"), new)


def test_exp2_pairs_fall_back_to_main_prompts_of_the_other_cue():
    p = exp2_set(["main", "random_label"])
    pairs = exp2_pairs(p)
    assert set(pairs.source) == {"shuffled", "other_cue_main"}


def test_exp1_order_pairs():
    cfg = PromptConfig(name="t", experiment="exp1", split="val", categories=["bird", "tool"],
                       m=[2], label_sets=["foo_bar"], n_demo_sets=2, order_design="patch_pairs")
    p = pd.DataFrame(generate(cfg))
    pairs = exp1_order_pairs(p)
    assert len(pairs) == len(p) // 2
    roles = p.set_index("prompt_id").order_role
    assert (roles[pairs.target_id] == "target").all() and (roles[pairs.source_id] == "source").all()


def test_recovery_and_bootstrap():
    assert recovery(0.05, 0.05, 0.65) == 0 and abs(recovery(0.65, 0.05, 0.65) - 1) < 1e-9
    assert np.isnan(recovery(0.5, 0.5, 0.5))
    v = np.r_[np.ones(50), np.zeros(50)]
    lo, hi = bootstrap_mean(v, np.repeat(np.arange(20), 5), n_boot=300)
    assert lo < 0.5 < hi


def test_group_bootstrap_resamples_whole_groups():
    # one group holds every 1: a draw either has it or not, so means sit at multiples of 1/20
    v = np.r_[np.ones(5), np.zeros(95)]
    draws = group_bootstrap({"v": v}, np.repeat(np.arange(20), 5), lambda m: m["v"],
                            n_boot=200)
    assert np.allclose(draws * 20, np.round(draws * 20))
    assert 0 <= draws.min() and draws.max() <= 1


def test_recovery_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"query_item": np.repeat([f"i{k}" for k in range(40)], n // 40),
                       "baseline_correct": rng.random(n) < 0.2,
                       "source_correct": rng.random(n) < 0.8,
                       "correct": rng.random(n) < 0.5})
    point = recovery(df.correct.mean(), df.baseline_correct.mean(), df.source_correct.mean())
    lo, hi = recovery_ci(df, n_boot=500)
    assert lo < point < hi and 0 < lo and hi < 1


def test_paired_change_ci():
    before = np.zeros(200)
    after = np.r_[np.ones(100), np.zeros(100)]
    lo, hi = paired_change_ci(after, before, np.repeat(np.arange(40), 5), n_boot=500)
    assert lo < 0.5 < hi and lo > 0.2
    lo0, hi0 = paired_change_ci(before, before, np.repeat(np.arange(40), 5), n_boot=100)
    assert lo0 == hi0 == 0
