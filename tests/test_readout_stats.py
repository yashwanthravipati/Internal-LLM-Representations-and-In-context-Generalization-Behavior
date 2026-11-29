"""H4 readout statistics (scripts/run_exp3_readout_stats.py) on synthetic readouts."""

import importlib.util

import numpy as np
import pandas as pd

from icl_geometry import io

spec = importlib.util.spec_from_file_location(
    "run_exp3_readout_stats", io.REPO_ROOT / "scripts" / "run_exp3_readout_stats.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def synthetic(seed=0, n_items=40, effect=0.1, cue_offset=0.3):
    """Per-prompt readouts. Each cue has a fixed offset (as the attribute words do); explicit
    prompts add `effect`; correctness on incongruent main prompts follows the readout within a
    cell only through noise, so the within-cell AUROC should be about 0.5."""
    rng = np.random.default_rng(seed)
    rows = []
    for cue, off in (("A", cue_offset), ("B", -cue_offset)):
        for i in range(n_items):
            for cond in ("main", "random_label", "explicit_rule"):
                for cg in (False, True):
                    r = off + (effect if cond == "explicit_rule" else 0) + 0.05 * rng.normal()
                    # correctness differs between cues (cue A learned), not within them
                    correct = rng.random() < (0.9 if cue == "A" else 0.3)
                    rows.append({"prompt_id": f"{cue}{i}{cond}{cg}", "domain": "d",
                                 "cued_attr": cue, "m": 4, "condition": cond, "congruent": cg,
                                 "correct": correct, "rule_readout": r,
                                 "query_item": f"{cue}{i}"})
    return pd.DataFrame(rows)


def test_contrasts_and_within_cell_auroc():
    p = synthetic()
    s = rs.statistics(p)
    assert abs(s["main_minus_random_label"]) < 0.02
    assert abs(s["explicit_minus_random_label"] - 0.1) < 0.02
    # pooled over cues the readout would "predict" correctness (cue A: high readout, mostly
    # correct); within cells it must not
    from sklearn.metrics import roc_auc_score
    g = p[(p.condition == "main") & ~p.congruent]
    assert roc_auc_score(g.correct, g.rule_readout) > 0.8
    assert abs(s["auroc_within_cell_main"] - 0.5) < 0.15


def test_bootstrap_covers_the_planted_effect():
    t = rs.bootstrap(synthetic(effect=0.1), n_boot=60).set_index("statistic")
    r = t.loc["explicit_minus_random_label"]
    assert r.ci_low < 0.1 < r.ci_high and r.ci_low > 0
    r = t.loc["main_minus_random_label"]
    assert r.ci_low < 0 < r.ci_high


def test_windows_are_state_indices_not_lens_layers():
    """Lens layer l reads state l + 1, so the state window 15-16 is lens layers 14-15."""
    rows = [{"prompt_id": f"p{c}", "position": "decision", "layer": layer, "domain": "d",
             "cued_attr": "A", "m": 4, "condition": c, "congruent": False, "correct": True,
             "rule_readout": float(layer)}
            for c in ("main", "random_label") for layer in range(13, 18)]
    prompts = pd.DataFrame({"prompt_id": ["pmain", "prandom_label"], "query_item": ["x", "y"]})
    p = rs.per_prompt(pd.DataFrame(rows), prompts, "decision", [15, 16])
    assert np.allclose(p.rule_readout, 14.5)


def test_parse_windows():
    assert rs.parse_windows("decision:15-17,query_item:2-2") == {
        "decision": [15, 16, 17], "query_item": [2]}
