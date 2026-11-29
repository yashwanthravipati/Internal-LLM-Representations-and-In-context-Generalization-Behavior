"""Human conceptual geometry (THINGS) as a predictor of in-context difficulty (D-026, T-029).

The THINGS similarity embedding (Hebart et al. 2020, 2023) places 1,854 object concepts in a
66-dimensional space learned from millions of human odd-one-out judgements. Our items are
matched to THINGS concepts by word; words with several THINGS senses (bat1, bat2, ...) are left
out rather than guessed. Eq. 1 is then computed from each category's items in the human space,
and compared with the same computation in the LLM's neutral states on the same items.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr


def _key(word: str) -> str:
    return str(word).strip().lower().replace("_", " ")


def load_things(directory: str | Path) -> tuple[np.ndarray, pd.DataFrame]:
    """(embedding [n_concepts, 66], metadata with uniqueID and Word, rows in the same order)."""
    d = Path(directory)
    emb = pd.read_csv(d / "spose_embedding_66d_sorted.txt", sep=r"\s+", header=None).to_numpy()
    meta = pd.read_csv(d / "concepts-metadata_things.tsv", sep="\t")
    ids = [x.strip() for x in (d / "unique_id.txt").read_text().splitlines() if x.strip()]
    if list(meta.uniqueID) != ids or len(ids) != len(emb):
        raise ValueError("THINGS files are not aligned (run scripts/fetch_things.py again)")
    return emb, meta


def match_items(items: list[str], meta: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    """({item: THINGS row} for items naming exactly one concept, items left out as ambiguous)."""
    rows: dict[str, list[int]] = {}
    for i, w in enumerate(meta.Word):
        rows.setdefault(_key(w), []).append(i)
    found, ambiguous = {}, []
    for it in items:
        r = rows.get(_key(it), [])
        if len(r) == 1:
            found[it] = r[0]
        elif len(r) > 1:
            ambiguous.append(it)
    return found, ambiguous


def rsa(X: np.ndarray, Y: np.ndarray) -> float:
    """Spearman correlation between the correlation-distance RDMs of X and Y (same rows)."""
    return float(spearmanr(pdist(X, "correlation"), pdist(Y, "correlation")).statistic)
