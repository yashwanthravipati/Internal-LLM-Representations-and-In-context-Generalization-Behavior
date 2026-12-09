"""Which components write the label-order habit into the answer position (D-040; exploratory).

An LLM analogue of Akrami et al. (2018), where inactivating rat posterior parietal cortex removed
the influence of past stimuli on choices and improved performance. At m = 2 the model mostly
continues the demo labels' pattern (D-023 P2), patching puts that habit at the answer position
(D-030), and removing one "order direction" there removed only ~17% of it (D-031).

Each component (a head or an MLP, `models/ablation.py`) is mean-ablated alone at the answer
token, and its effect on the margin toward the correct label, delta_i, is split using the
prompts' label patterns (continues: the pattern implies the correct label; breaks: the
incorrect one; none: no simple pattern). Within a label set, continues and breaks prompts are
balanced, so

* order push   = (mean delta | continues - mean delta | breaks) / 2: how much the component pushes
  answers toward the label the pattern implies (negative: ablating it weakens the habit);
* evidence     = (mean delta | continues + mean delta | breaks) / 2: the change in the margin
  toward the correct label with the pattern's push cancelled (negative: it carried evidence);
* none         = mean delta | none.

Habit carriers are the components with a negative order push, ranked by it. The set size k is
chosen on held-out val prompts by joint ablation of the top k against random sets of the same
composition (`draw_matched`), as for the order direction in D-031: the largest reduction of the
order effect beyond the random sets among the k whose ablation lowers accuracy on prompts without
a simple pattern by at most a set amount beyond them (a damage check).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ("continues", "breaks", "none")


def push_and_evidence(delta: np.ndarray, pattern_answer) -> dict[str, np.ndarray | float]:
    """delta: [..., N] change in the margin toward the correct label per prompt (ablated minus
    unablated). Returns order_push, evidence and none (each [...] or a float)."""
    pa = np.asarray(pattern_answer)
    d = np.asarray(delta, float)
    mean = {g: d[..., pa == g].mean(-1) if (pa == g).any() else np.full(d.shape[:-1], np.nan)
            for g in GROUPS}
    return {"order_push": (mean["continues"] - mean["breaks"]) / 2,
            "evidence": (mean["continues"] + mean["breaks"]) / 2,
            "none": mean["none"]}


def rank_habit(table: pd.DataFrame) -> list[str]:
    """Names of the components whose ablation weakens the habit (order_push < 0), strongest
    first (ties by name, for a reproducible order)."""
    t = table[table.order_push < 0].sort_values(["order_push", "name"])
    return t.name.tolist()


def rank_pure(table: pd.DataFrame) -> list[str]:
    """Habit carriers whose ablation alone does not lower the evidence score (order_push < 0,
    evidence >= 0), strongest habit first (D-040, exploratory: after the val scan showed the
    strongest carriers also carry evidence)."""
    t = table[(table.order_push < 0) & (table.evidence >= 0)].sort_values(["order_push", "name"])
    return t.name.tolist()


def size_percentiles(table: pd.DataFrame) -> pd.Series:
    """Each component's write-size percentile among components of its kind (0..1)."""
    return table.groupby("kind").write_size.rank(pct=True)


def draw_matched(selected: list[str], table: pd.DataFrame, exclude: set[str],
                 rng: np.random.Generator, band: float = 0.1) -> list[str]:
    """A random control set for `selected`: for each selected component, a different component
    of the same kind whose write size is within `band` of its percentile (doubling the band
    until one is free), never a selected one, one in `exclude` or one already drawn."""
    t = table.set_index("name")
    pct = size_percentiles(table.reset_index(drop=True)).set_axis(table.name.to_numpy())
    taken: set[str] = set(selected)
    out = []
    for name in selected:
        kind, p = t.loc[name, "kind"], pct[name]
        pool = [n for n in t.index[t.kind == kind] if n not in exclude and n not in taken]
        if not pool:
            raise ValueError(f"no {kind} component left to match {name}")
        b = band
        while True:
            cand = [n for n in pool if abs(pct[n] - p) <= b]
            if cand or b >= 1:
                break
            b *= 2
        pick = str(rng.choice(sorted(cand or pool)))
        taken.add(pick)
        out.append(pick)
    return out


def choose_k(sel: pd.DataFrame, max_none_drop: float) -> tuple[int, bool]:
    """The set size: the largest order-effect reduction beyond the matched sets among sizes
    whose none-accuracy drop beyond them is at most max_none_drop. Returns (k, passed); if no
    size passes, the size with the smallest none drop (passed False)."""
    ok = sel[sel.none_drop_beyond_matched <= max_none_drop]
    if ok.empty:
        return int(sel.loc[sel.none_drop_beyond_matched.idxmin(), "k"]), False
    return int(ok.loc[ok.reduction_beyond_matched.idxmax(), "k"]), True
