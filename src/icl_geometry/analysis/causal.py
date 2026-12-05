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


def group_bootstrap(columns: dict[str, np.ndarray], groups: np.ndarray, stat,
                    n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap draws of `stat(means)`, resampling groups (query items) with all their rows.
    `means` maps each column name to its mean over the resampled rows, so ratios of means
    (recovery) and differences of paired means are resampled together."""
    g = pd.Series(np.asarray(groups)).astype("category").cat.codes.to_numpy()
    n = int(g.max()) + 1
    counts = np.bincount(g, None, n)
    sums = {k: np.bincount(g, np.asarray(v, dtype=float), n) for k, v in columns.items()}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        tot = max((w * counts).sum(), 1)
        out[b] = stat({k: (w * s).sum() / tot for k, s in sums.items()})
    return out


def demo_contexts(prompts: pd.DataFrame) -> pd.Series:
    """prompt_id -> the prompt's demo context: its text without the final (query) line. Exp 2
    targets with the same demos share one, and the patching effect at the answer position
    depends on those demos, so a bootstrap over contexts treats them as one cluster (D-030)."""
    p = prompts.set_index("prompt_id")
    return p.text.str.rsplit("\n", n=1).str[0]


def recovery_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                group: str = "query_item") -> tuple[float, float]:
    """95% CI of `recovery` over `group` (query items by default), from rows with correct,
    baseline_correct and source_correct (as in patched.parquet). Draws where the source and
    target accuracies tie are dropped."""
    draws = recovery_draws(df, n_boot, seed, group)
    draws = draws[np.isfinite(draws)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired_change_ci(after: np.ndarray, before: np.ndarray, groups: np.ndarray,
                     n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of mean(after - before) over query items (paired rows)."""
    draws = group_bootstrap({"d": np.asarray(after, float) - np.asarray(before, float)},
                            groups, lambda m: m["d"], n_boot, seed)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def bootstrap_p(draws: np.ndarray, null: float, greater: bool = True) -> float:
    """One-sided bootstrap p of `estimate > null` (or `< null`): the share of draws on the
    null side, (1 + #) / (1 + n) so it is never 0."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan")
    k = np.sum(d <= null) if greater else np.sum(d >= null)
    return float((1 + k) / (1 + len(d)))


def equivalence(draws: np.ndarray, margin: float) -> dict:
    """Two one-sided bootstrap tests that the estimate lies inside (-margin, margin): p is the
    larger of the two, so H0 (outside the margin) is rejected at 5% exactly when the 90%
    bootstrap interval lies inside the margin (up to the +1 correction)."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):  # undefined everywhere (e.g. recovery with tied accuracies): no test
        return {"p": float("nan"), "ci90": [float("nan"), float("nan")]}
    p = max(bootstrap_p(d, -margin, greater=True), bootstrap_p(d, margin, greater=False))
    return {"p": p, "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def recovery_draws(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                   group: str = "query_item") -> np.ndarray:
    """Bootstrap draws of recovery over `group` (rows as in patched.parquet). Draws where the
    resampled source and target accuracies tie are NaN."""
    return group_bootstrap(
        {"p": df.correct, "t": df.baseline_correct, "s": df.source_correct},
        df[group].to_numpy(), lambda m: recovery(m["p"], m["t"], m["s"]), n_boot, seed)


def paired_contrast(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000,
                    seed: int = 0, group: str = "query_item") -> tuple[float, np.ndarray, int]:
    """(estimate, bootstrap draws, n) of mean accuracy under condition a minus under condition b
    on the same targets (rows as in patched.parquet; resampling `group`, query items by
    default)."""
    a, b = a.set_index("target_id"), b.set_index("target_id")
    common = a.index.intersection(b.index)
    if not len(common):
        raise ValueError("the two conditions share no targets")
    a, b = a.loc[common], b.loc[common]
    d = a.correct.to_numpy(float) - b.correct.to_numpy(float)
    draws = group_bootstrap({"d": d}, a[group].to_numpy(), lambda m: m["d"], n_boot, seed)
    return float(d.mean()), draws, len(common)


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
