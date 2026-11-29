"""Pairs and summaries for the causal patching tests (T-044, D-026).

Exp 2 (Mante vs Flesch), on a fixed-context prompt set (every remaining item is a query of
each context, for main and random-label demos, so each query item appears under both cues).
Targets are main-condition prompts whose query is incongruent (the two rules disagree):

* item <- shuffled: the query item's states from the random-label twin (same demos, labels
  shuffled). If the demonstrated rule is not stored in the item's representation (selection at
  the readout, H2b), accuracy barely changes.
* item <- other cue: the same item's states from a prompt cued on the other attribute with the
  same demo items in the same order (its `swapped_cue` twin, review C2), so only the cue
  differs. If the item's representation is reshaped toward the cued attribute (H2a), accuracy
  drops. Prompt sets without swapped_cue prompts fall back to the main prompt of the other cue
  (other demos too; source "other_cue_main"). Caveat for the write-up: relabelling changes the
  demo-label sequence, so this source's label order always differs from the target's (as does
  the shuffled twin's); the item and demo order are matched, the label sequence is not.
* decision <- other cue: the answer position's states from that prompt. If the decision lives
  there, the target's answer follows the source's answer.
* decision <- shuffled: the answer position's states from the random-label twin.

Exp 1 (order effects), on an `order_design: patch_pairs` set: the target's labels alternate so
the answer breaks the pattern; the source has the same demos in a non-alternating order that
also ends on the correct label. Patching one state at a time shows where the order takes over.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EXP2_KINDS = {  # name: (position patched, source)
    "item <- shuffled": ("query_item", "shuffled"),
    "item <- other cue": ("query_item", "other_cue"),
    "decision <- other cue": ("decision", "other_cue"),
    "decision <- shuffled": ("decision", "shuffled"),
}


def exp2_pairs(prompts: pd.DataFrame) -> pd.DataFrame:
    """target_id, source_id, source ("shuffled" | "other_cue" | "other_cue_main") for every
    incongruent main-condition prompt that has the matching source in the set. The swapped_cue
    twin of a target has the same context key and the target's uncued attribute as its cue."""
    p = prompts.reset_index(drop=True)
    ctx = ["domain", "m", "label_set", "label_map", "demo_set", "order", "query_item"]
    main = p[p.condition == "main"]
    shuffled = p[p.condition == "random_label"].set_index([*ctx, "cued_attr"]).prompt_id
    swapped = p[p.condition == "swapped_cue"]
    if len(swapped):
        other, other_name = swapped.set_index([*ctx, "cued_attr"]).prompt_id, "other_cue"
    else:
        other, other_name = main.set_index([*ctx, "cued_attr"]).prompt_id, "other_cue_main"
    for idx in (shuffled, other):
        if idx.index.duplicated().any():
            raise ValueError("source keys are not unique")
    rows = []
    for r in main[~main.congruent.astype(bool)].itertuples():
        key = tuple(getattr(r, c) for c in ctx)
        tw = shuffled.get((*key, r.cued_attr))
        if tw is not None:
            rows.append({"target_id": r.prompt_id, "source_id": tw, "source": "shuffled"})
        oc = other.get((*key, r.uncued_attr))
        if oc is not None:
            rows.append({"target_id": r.prompt_id, "source_id": oc, "source": other_name})
    return pd.DataFrame(rows, columns=["target_id", "source_id", "source"])


def exp1_order_pairs(prompts: pd.DataFrame) -> pd.DataFrame:
    """target_id, source_id per `pair_id` of a patch_pairs prompt set."""
    if "pair_id" not in prompts:
        raise ValueError("not a patch_pairs prompt set (no pair_id)")
    w = prompts.pivot_table(index="pair_id", columns="order_role", values="prompt_id",
                            aggfunc="first")
    return pd.DataFrame({"target_id": w["target"].to_numpy(), "source_id": w["source"].to_numpy(),
                         "source": "other_order"})


def recovery(acc_patched: float, acc_target: float, acc_source: float) -> float:
    """Share of the target-to-source accuracy difference a patch restores (0 = none, 1 = all)."""
    gap = acc_source - acc_target
    return float((acc_patched - acc_target) / gap) if abs(gap) > 1e-9 else float("nan")


def bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                   seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling groups (query items) with all their rows."""
    v = np.asarray(values, dtype=float)
    g = pd.Series(np.asarray(groups)).astype("category").cat.codes.to_numpy()
    n = g.max() + 1
    sums, counts = np.bincount(g, v, n), np.bincount(g, None, n)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        means.append((w * sums).sum() / max((w * counts).sum(), 1))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
