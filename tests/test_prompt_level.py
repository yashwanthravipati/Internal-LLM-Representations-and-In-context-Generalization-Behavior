"""Prompt-level prototype analysis (T-025) on synthetic data with known answers."""

import numpy as np
import pandas as pd

from icl_geometry.analysis.prompt_level import (
    learner_summary,
    mean_task_rho,
    partial_spearman_within,
    prompt_margins,
    spearman_within_groups,
    task_rhos,
)


def synthetic(seed=0, n_cats=4, n_items=20, d=30, m=3, n_prompts=40, sep=3.0):
    """Gaussian categories; every ordered pair gets n_prompts prompts with m demos per class."""
    rng = np.random.default_rng(seed)
    means = sep * rng.standard_normal((n_cats, d)) / np.sqrt(d) * np.sqrt(d / 4)
    items = {c: [f"c{c}_i{i}" for i in range(n_items)] for c in range(n_cats)}
    names = [i for c in items for i in items[c]]
    pos = {it: k for k, it in enumerate(names)}
    R = np.concatenate([means[c] + rng.standard_normal((n_items, d)) for c in range(n_cats)])
    rows = []
    for a in range(n_cats):
        for b in range(n_cats):
            if a == b:
                continue
            for _ in range(n_prompts):
                pa, pb = rng.permutation(items[a]), rng.permutation(items[b])
                demos = [{"item": x, "category": a} for x in pa[:m]] + [
                    {"item": x, "category": b} for x in pb[:m]]
                rows.append({"a": a, "b": b, "m": m, "query_item": pa[m],
                             "demos": [demos[i] for i in rng.permutation(2 * m)]})
    return pd.DataFrame(rows), R, pos, items


def test_margins_match_a_direct_computation():
    df, R, pos, items = synthetic()
    mg = prompt_margins(df, R, pos, items, chunk=7)  # chunking must not change anything
    r = df.iloc[5]
    x = R[pos[r.query_item]]
    A = np.array([R[pos[d["item"]]] for d in r.demos if d["category"] == r.a])
    B = np.array([R[pos[d["item"]]] for d in r.demos if d["category"] == r.b])
    pa, pb = A.mean(0), B.mean(0)
    proto = (x - (pa + pb) / 2) @ (pa - pb) / ((pa - pb) @ (pa - pb))
    da, db = ((A - x) ** 2).sum(1).min(), ((B - x) ** 2).sum(1).min()
    ca = np.mean([R[pos[i]] for i in items[r.a] if i != r.query_item], axis=0)  # query left out
    cb = np.mean([R[pos[i]] for i in items[r.b]], axis=0)
    cent = (x - (ca + cb) / 2) @ (ca - cb) / ((ca - cb) @ (ca - cb))
    assert np.allclose(mg.iloc[5].to_numpy(), [proto, (db - da) / (db + da), cent])
    assert mg.notna().all().all()


def test_query_on_its_own_prototype_scores_one_half():
    df, R, pos, items = synthetic(m=1, n_prompts=3)
    R = R.copy()
    for r in df.itertuples():  # m = 1: move the query onto its class's only demo
        demo = next(d["item"] for d in r.demos if d["category"] == r.a)
        R[pos[r.query_item]] = R[pos[demo]]
    mg = prompt_margins(df.iloc[:1], R, pos, items)
    assert np.isclose(mg.proto_margin.iloc[0], 0.5)
    assert np.isclose(mg.exemplar_margin.iloc[0], 1.0)  # distance 0 to its own class's demo


def test_planted_learners_are_told_apart():
    df, R, pos, items = synthetic(seed=1)
    df = df.join(prompt_margins(df, R, pos, items))
    rng = np.random.default_rng(2)
    noise = 0.02 * rng.standard_normal(len(df))
    # (i) an LLM that is a prototype learner on the shown demos
    df["y"] = df.proto_margin + noise
    assert mean_task_rho(task_rhos(df, "proto_margin", "y")) > 0.9
    assert mean_task_rho(task_rhos(df, "proto_margin", "y")) > mean_task_rho(
        task_rhos(df, "centroid_margin", "y"))
    assert spearman_within_groups(df, "proto_margin", "y", "m") > 0.9
    assert partial_spearman_within(df, "proto_margin", "y", "centroid_margin") > 0.6
    assert abs(partial_spearman_within(df, "centroid_margin", "y", "proto_margin")) < 0.1
    # (ii) an LLM that recognises the categories and ignores which demos it saw
    df["y"] = df.centroid_margin + noise
    assert partial_spearman_within(df, "centroid_margin", "y", "proto_margin") > 0.6
    assert abs(partial_spearman_within(df, "proto_margin", "y", "centroid_margin")) < 0.1
    # (iii) an LLM unrelated to geometry
    df["y"] = rng.standard_normal(len(df))
    assert abs(mean_task_rho(task_rhos(df, "proto_margin", "y"))) < 0.1


def test_group_statistics_skip_undefined_groups_and_learner_summary():
    df = pd.DataFrame({"a": [0] * 4 + [1] * 4, "b": 9, "m": 2,
                       "x": [1, 2, 3, 4, 1, 2, 3, 4], "y": [1, 2, 3, 4, 5, 5, 5, 5],
                       "correct": [True] * 6 + [False] * 2})
    t = task_rhos(df, "x", "y")
    assert np.isclose(t.rho.iloc[0], 1.0) and np.isnan(t.rho.iloc[1])  # constant y: undefined
    assert np.isclose(mean_task_rho(t), 1.0)
    assert np.isclose(spearman_within_groups(df, "x", "y", ["a"]), 1.0)
    s = learner_summary(df.assign(margin=[1, 1, 1, -1, 1, 1, -1, -1]), "margin")
    assert np.isclose(s["learner_accuracy"], 5 / 8) and np.isclose(s["llm_accuracy"], 6 / 8)
    assert np.isclose(s["agreement"], 7 / 8)
