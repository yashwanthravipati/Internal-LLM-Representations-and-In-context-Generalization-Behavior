"""scripts/run_exp1_prompt_predictor.py: the query-blind prior (D-035) on synthetic data."""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from icl_geometry import io

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "run_exp1_prompt_predictor", io.REPO_ROOT / "scripts" / "run_exp1_prompt_predictor.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def planted(n, w_true, seed):
    """margin = category evidence + w_true x prior: the prior masks the evidence."""
    rng = np.random.default_rng(seed)
    ev = rng.normal(0.6, 1.0, n)
    prior = rng.normal(0, 2.0, n)
    return pd.DataFrame({"margin": ev + w_true * prior, "prior": prior,
                         "m": rng.choice([2, 4], n),
                         "pattern_answer": rng.choice(["continues", "breaks", "none"], n)})


def test_prior_removal_recovers_the_planted_weight_on_val_and_applies_it_to_test():
    val, test = planted(20000, 0.7, 0), planted(20000, 0.7, 1)
    w, table, curve = pp.prior_removal(val, test)
    assert 0.6 <= w <= 0.8
    acc = table[table.pattern_answer == "all"].groupby("w").accuracy.mean()
    assert acc[w] > acc[0.0] + 0.05 and acc[w] > acc[1.0]
    assert set(table.w) == {0.0, w, 1.0} and len(curve) == len(pp.W_GRID)


def test_add_prior_reads_cf_margin_and_refuses_uncalibrated_runs(tmp_path, monkeypatch):
    df = pd.DataFrame({"prompt_id": ["a", "b"], "cf_margin": [0.5, -1.0]})
    out = pp.add_prior(df, [])
    assert list(out.prior) == [0.5, -1.0]
    with pytest.raises(SystemExit):
        pp.add_prior(df.assign(cf_margin=[0.5, np.nan]), [])
