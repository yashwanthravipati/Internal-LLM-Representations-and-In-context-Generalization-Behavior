"""Logistic model with clustered uncertainty (D-026 as amended, T-100; review C4)."""

import numpy as np
import pandas as pd
from scipy.special import expit

from icl_geometry.analysis.clustered_logit import fit_clustered_logit, model_frame

SEQS = ["0101", "1010", "0011", "1100", "0110", "1001"]


def simulate(seed=0, beta_snr=0.8, gamma_alt=2.0, cat_sd=0.0, snr_from_categories=False,
             n_cats=12, per_task=12):
    """Prompts in tasks (a, b). The SNR is a task-level variable; with `snr_from_categories`
    it is built from category-level terms, and `cat_sd` adds category effects to the outcome,
    so SNR and outcome share category structure without any SNR effect when beta_snr = 0."""
    from icl_geometry.analysis.order import pattern, pattern_answer

    rng = np.random.default_rng(seed)
    cats = [f"c{i}" for i in range(n_cats)]
    u = dict(zip(cats, rng.normal(0, cat_sd, n_cats), strict=True))
    w = dict(zip(cats, rng.normal(size=n_cats), strict=True))
    rows = []
    for a in cats:
        for b in cats:
            if a == b:
                continue
            snr = w[a] + w[b] if snr_from_categories else rng.normal()
            for _ in range(per_task):
                s = SEQS[rng.integers(6)]
                rows.append({"a": a, "b": b, "m": 2, "snr": snr, "seq": s,
                             "pattern": pattern(s), "pattern_answer": pattern_answer(s),
                             "last_correct": float(s[-1] == "1"), "correct_label": " foo",
                             "_cat": u[a] + u[b]})
    df = pd.DataFrame(rows)
    alt = (df.pattern == "alternating") * np.where(df.pattern_answer == "continues", 1, -1)
    z = 0.3 + beta_snr * (df.snr - df.snr.mean()) / df.snr.std() + gamma_alt * alt + df._cat
    df["correct"] = rng.random(len(df)) < expit(z)
    return df


def test_recovers_planted_effects():
    tab, info = fit_clustered_logit(model_frame(simulate()), n_boot=100)
    assert info["converged"] and info["n_boot_failed"] == 0
    t = tab.set_index("term")
    assert abs(t.estimate["snr_z"] - 0.8) < 0.15
    assert abs(t.estimate["alt_continues"] - 2.0) < 0.4
    assert abs(t.estimate["alt_breaks"] + 2.0) < 0.4
    assert ((t.boot_ci_low < t.estimate) & (t.estimate < t.boot_ci_high)).all()
    assert t.boot_ci_low["snr_z"] < 0.8 < t.boot_ci_high["snr_z"]


def test_task_level_snr_with_category_structure_gets_wide_intervals():
    """Review C4: the SNR varies by task and shares category structure with the outcome, with
    no SNR effect. Naive SEs treat prompts as independent and are far too narrow; pair clusters
    widen them a little but miss the dependence across pairs that share a category; the
    category bootstrap does not, and its interval covers 0."""
    df = simulate(seed=1, beta_snr=0.0, cat_sd=0.8, snr_from_categories=True)
    tab, _ = fit_clustered_logit(model_frame(df), n_boot=200)
    r = tab.set_index("term").loc["snr_z"]
    boot_half = (r.boot_ci_high - r.boot_ci_low) / 2
    assert r.cluster_se > r.naive_se
    assert boot_half > 3 * 1.96 * r.cluster_se
    assert r.boot_ci_low < 0 < r.boot_ci_high
