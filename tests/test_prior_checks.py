"""scripts/run_exp1_prior_checks.py helpers (D-036) on data with known answers."""

import importlib.util
import sys

import numpy as np
import pandas as pd

from icl_geometry import io

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "run_exp1_prior_checks", io.REPO_ROOT / "scripts" / "run_exp1_prior_checks.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def test_leave_one_out_stratified_batch_estimate():
    df = pd.DataFrame({"ctx": ["c"] * 5, "correct_first": [True, True, True, False, False],
                       "margin_first": [3.0, 1.0, 2.0, -1.0, -3.0]})
    out = pc.loo_stratified_batch(df)
    # query 0 (first class): first-class mean without it (1+2)/2 = 1.5; second-class mean -2
    assert np.isclose(out[0], 0.5 * (1.5 - 2.0))
    # query 3 (second class): second-class mean without it -3; first-class mean 2
    assert np.isclose(out[3], 0.5 * (2.0 - 3.0))
    lone = pd.DataFrame({"ctx": ["d", "d"], "correct_first": [True, False],
                         "margin_first": [1.0, -1.0]})
    assert np.isnan(pc.loo_stratified_batch(lone)).all()  # no other query of the class


def test_oracle_accuracy_is_the_best_threshold():
    x = np.array([-2.0, -1.0, 0.5, 1.0, 3.0])
    y = np.array([False, True, False, True, True])
    best = max(((x > t) == y).mean() for t in np.r_[-np.inf, x])
    assert np.isclose(pc.oracle_accuracy(x, y), best)
    assert pc.oracle_accuracy(np.array([1.0, 2.0]), np.array([True, True])) == 1.0


def test_rule_predictions_for_the_balanced_orders():
    r = pc.rule_predictions("FSFS")  # alternating; the alternation continues with F
    assert r["recency"] == -1 and r["anti_recency"] == 1 and r["alternation"] == 1
    assert r["bigram_successor"] == 1 and r["period4_cycle"] == 1
    r = pc.rule_predictions("FFSS")
    assert np.isnan(r["alternation"]) and r["bigram_successor"] == -1 and r["recency"] == -1
    r = pc.rule_predictions("FSSF")
    assert r["bigram_successor"] == -1 and r["period4_cycle"] == 1


def test_additive_fit_recovers_planted_item_and_context_terms():
    rng = np.random.default_rng(0)
    items = [f"q{i}" for i in range(40)]
    beta = dict(zip(items, rng.normal(1.0, 1.0, 40), strict=True))
    ctxs = [f"c{j}" for j in range(30)]
    gamma = dict(zip(ctxs, rng.normal(0, 0.8, 30), strict=True))
    rows = []
    for c in ctxs:
        for q in rng.choice(items, 15, replace=False):
            s = rng.choice([1.0, -1.0])
            rows.append({"ctx": c, "query_item": q, "sign": s,
                         "margin": beta[q] + s * gamma[c] + rng.normal(0, 0.05)})
    df = pd.DataFrame(rows)
    fit = pc.fit_additive(df)
    assert fit["r2_additive"] > 0.99
    g = fit["gamma"]
    assert np.corrcoef(g[ctxs], [gamma[c] for c in ctxs])[0, 1] > 0.99
    assert fit["r2_additive"] > max(fit["r2_items_only"], fit["r2_context_only"])


def test_unlabeled_batch_estimate_is_the_mean_of_the_other_queries():
    df = pd.DataFrame({"ctx": ["c", "c", "c", "d"], "margin_first": [1.0, 2.0, 6.0, 5.0]})
    out = pc.loo_batch_unlabeled(df)
    assert np.allclose(out[:3], [4.0, 3.5, 1.5]) and np.isnan(out[3])
