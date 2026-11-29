"""Exp 1 statistics (D-016) on synthetic tasks with known answers."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm

from icl_geometry.analysis.exp1 import (
    add_m_dummies,
    bootstrap_ci,
    category_permutation_null,
    fit_snr_gain,
    incremental_r2,
    learning_slopes,
    llm_task_errors,
    permutation_null,
    spearman,
    spearman_within,
    split_half_reliability,
)

MS = (1, 2, 4, 8)


def synthetic_tasks(shared_pair_effect: bool, n_cats=10, seed=0):
    """Theory and LLM error both fall as 0.4 / m. The pair effect is shared between them only if
    `shared_pair_effect`; otherwise each has its own, independent pair effect."""
    rng = np.random.default_rng(seed)
    pairs = [(f"c{i}", f"c{j}") for i in range(n_cats) for j in range(n_cats) if i != j]
    eff_llm = {p: rng.normal(0, 0.05) for p in pairs}
    eff_th = eff_llm if shared_pair_effect else {p: rng.normal(0, 0.05) for p in pairs}
    rows = []
    for a, b in pairs:
        for m in MS:
            rows.append({"a": a, "b": b, "m": m,
                         "theory_error": 0.4 / m + eff_th[a, b],
                         "llm_error": 0.4 / m + eff_llm[a, b] + rng.normal(0, 0.01)})
    return pd.DataFrame(rows)


def test_within_m_removes_the_m_confound():
    df = synthetic_tasks(shared_pair_effect=False)
    assert spearman(df.theory_error, df.llm_error) > 0.5  # pooled rho: driven by m alone
    rho = spearman_within(df, "theory_error", "llm_error")
    assert abs(rho) < 0.15
    null = permutation_null(df, "theory_error", "llm_error", n_perm=200)
    assert abs(np.mean(null)) < 0.05 and np.mean(null >= rho) > 0.01


def test_within_m_detects_a_shared_pair_effect():
    df = synthetic_tasks(shared_pair_effect=True)
    rho = spearman_within(df, "theory_error", "llm_error")
    assert rho > 0.8
    null = permutation_null(df, "theory_error", "llm_error", n_perm=200)
    assert np.all(null < rho) and np.percentile(null, 95) < 0.2
    lo, hi = bootstrap_ci(df, lambda d: spearman_within(d, "theory_error", "llm_error"), 200)
    assert lo < rho < hi and lo > 0.6


def category_tasks(seed: int, shared: float = 0.0, n_cats=12):
    """Both variables made of category main effects (u_a + u_b for theory, v_a + v_b for the
    LLM), independent unless `shared` mixes u into v."""
    rng = np.random.default_rng(seed)
    cats = [f"c{i}" for i in range(n_cats)]
    u = dict(zip(cats, rng.standard_normal(n_cats), strict=True))
    v = {c: shared * u[c] + (1 - shared) * x
         for c, x in zip(cats, rng.standard_normal(n_cats), strict=True)}
    rows = [{"a": a, "b": b, "m": m, "theory_error": u[a] + u[b] + 0.3 * rng.normal(),
             "llm_error": v[a] + v[b] + 0.3 * rng.normal()}
            for a in cats for b in cats if a != b for m in (2, 4)]
    return pd.DataFrame(rows)


def test_category_null_is_wider_than_the_task_null_under_category_structure():
    """Review B2: with category main effects in both variables and no link between them, the
    task permutation null is too narrow; relabelling categories keeps that structure."""
    df = category_tasks(seed=0)
    cat = category_permutation_null(df, "theory_error", "llm_error", n_perm=300)
    task = permutation_null(df, "theory_error", "llm_error", n_perm=300)
    assert np.percentile(cat, 95) > 2 * np.percentile(task, 95)
    # a real shared category effect is still detected
    df1 = category_tasks(seed=1, shared=0.9)
    rho = spearman_within(df1, "theory_error", "llm_error")
    null = category_permutation_null(df1, "theory_error", "llm_error", n_perm=300)
    assert (np.sum(null >= rho) + 1) / (len(null) + 1) < 0.05


def synthetic_prompts(n_demo_sets: int, noise_sd: float, n_cats=8, seed=0):
    """Prompts and behavior in the generator / scorer formats. Each task has a true soft error;
    each prompt's margin scatters around its logit."""
    rng = np.random.default_rng(seed)
    prompts, beh = [], []
    for i in range(n_cats):
        for j in range(i + 1, n_cats):
            ca, cb = f"c{i}", f"c{j}"
            for m in MS:
                true = {ca: rng.uniform(0.05, 0.6), cb: rng.uniform(0.05, 0.6)}
                for lm in (0, 1):
                    for ds in range(n_demo_sets):
                        for q in (ca, cb):
                            pid = f"p{len(prompts)}"
                            prompts.append({
                                "prompt_id": pid, "category_pair": [ca, cb],
                                "query_attrs": {"category": q}, "m": m, "related": i < 4 <= j,
                                "label_map": lm, "demo_set": ds, "query_item": f"{q}_q{ds}",
                                "template_id": "arrow",
                                "demos": [{"item": f"{ca}_d"}, {"item": f"{cb}_d"}]})
                            margin = logit(1 - true[q]) + rng.normal(0, noise_sd)
                            beh.append({"prompt_id": pid, "margin": margin,
                                        "correct": margin > 0, "label_mass": 0.9})
    return pd.DataFrame(prompts), pd.DataFrame(beh)


def test_llm_task_errors_measures_and_features():
    prompts, beh = synthetic_prompts(n_demo_sets=2, noise_sd=1.0)
    feats = pd.DataFrame([{"item": it, "template": "arrow", "n_tokens": 1 + k % 2,
                           "zipf": float(k)}
                          for k, it in enumerate(sorted(set(prompts.query_item)
                                                        | {"c0_d", "c1_d"}))])
    tasks = llm_task_errors(prompts, beh, feats)
    n_cats = 8
    assert len(tasks) == n_cats * (n_cats - 1) * len(MS)  # every pair in both directions
    assert (tasks.n == 4).all()  # 2 label maps x 2 demo sets x 1 query
    t = tasks[(tasks.a == "c0") & (tasks.b == "c1") & (tasks.m == 2)].iloc[0]
    df = prompts.merge(beh)
    sel = df[(df.query_attrs.map(lambda q: q["category"]) == "c0")
             & df.category_pair.map(lambda p: tuple(p) == ("c0", "c1")) & (df.m == 2)]
    assert np.isclose(t.soft_error, expit(-sel.margin).mean())
    assert np.isclose(t.error, 1 - sel.correct.mean())
    assert {"zipf_query", "zipf_demos", "n_tokens_query"} <= set(tasks.columns)
    assert tasks.zipf_demos.notna().sum() > 0


def test_split_half_reliability_tracks_noise_and_prompt_count():
    few = split_half_reliability(*synthetic_prompts(n_demo_sets=2, noise_sd=3.0), "soft_error")
    many = split_half_reliability(*synthetic_prompts(n_demo_sets=16, noise_sd=3.0),
                                  "soft_error")
    clean = split_half_reliability(*synthetic_prompts(n_demo_sets=2, noise_sd=0.1),
                                   "soft_error")
    assert few["reliability"] < many["reliability"] < 1
    assert clean["reliability"] > 0.95
    assert np.isclose(many["rho_ceiling"], np.sqrt(many["reliability"]))
    assert few["reliability_2x_prompts"] > few["reliability"]
    assert few["prompts_per_task"] == 4 and many["prompts_per_task"] == 32


def test_fit_snr_gain_recovers_alpha():
    rng = np.random.default_rng(0)
    snr = rng.uniform(-0.5, 3, 500)
    err = norm.sf(2.0 * snr) + rng.normal(0, 0.01, 500)
    assert abs(fit_snr_gain(snr, err) - 2.0) < 0.1
    assert abs(fit_snr_gain(snr, norm.sf(snr)) - 1.0) < 0.01


def test_incremental_r2_over_baselines():
    rng = np.random.default_rng(0)
    df = synthetic_tasks(shared_pair_effect=True)
    df["irrelevant"] = rng.normal(size=len(df))
    df["split"] = np.where(df.a.isin([f"c{i}" for i in range(5)]), "val", "test")
    mcols = add_m_dummies(df, list(MS))
    assert mcols == ["m_2", "m_4", "m_8"]
    fit, ev = df[df.split == "val"], df[df.split == "test"]
    res = incremental_r2(fit, ev, mcols + ["irrelevant"], ["theory_error"], "llm_error",
                         n_boot=200)
    assert res["gain"] > 0.05 and res["ci95"][0] > 0 and res["r2_full"] > 0.9
    null = incremental_r2(fit, ev, mcols + ["theory_error"], ["irrelevant"], "llm_error",
                          n_boot=200)
    assert abs(null["gain"]) < 0.01


def test_learning_slopes():
    rows = [{"a": "x", "b": "y", "m": m, "u": 0.5 - 0.1 * np.log2(m), "v": 0.2}
            for m in MS] + [{"a": "x", "b": "z", "m": 1, "u": 0.3, "v": 0.3}]
    s = learning_slopes(pd.DataFrame(rows), ["u", "v"])
    assert len(s) == 1  # (x, z) has a single m and is skipped
    assert np.isclose(s.u[0], -0.1) and np.isclose(s.v[0], 0.0)
