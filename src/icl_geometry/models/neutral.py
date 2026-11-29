"""Neutral (context-free) item representations (T-021).

Each item is embedded in K carrier texts with no demonstrations, and the state at the item's
last subtoken is read at every layer. No carrier puts the item at position 0 (Qwen has no BOS
token, so the first position acts as an attention sink). Carriers mix the two tokenizations
of an item: after a space (" dog") and at the start of a line ("dog", as in the `arrow`
template).

D-011 (proposed): the neutral representation is the mean over carriers; per-carrier states
are kept for the sensitivity analysis (carriers as extra manifold samples).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icl_geometry import io
from icl_geometry.models.activations import extract_states
from icl_geometry.models.loading import LoadedModel

CARRIERS = (
    "The word is {item}",
    "Here is one example: {item}",
    "Item: {item}",
    "Next line:\n{item} ->",  # matches the `arrow` template's line-initial tokenization
)


def carrier_texts(item: str) -> list[tuple[str, tuple[int, int]]]:
    out = []
    for c in CARRIERS:
        pre = c.split("{item}")[0]
        out.append((c.format(item=item), (len(pre), len(pre) + len(item))))
    return out


def neutral_states(lm: LoadedModel, items: list[str], batch_size: int = 32,
                   progress: bool = False) -> np.ndarray:
    """[n_items, n_carriers, n_layers + 1, d_model] float16."""
    texts, spans = [], []
    for it in items:
        for text, span in carrier_texts(it):
            texts.append(text)
            spans.append(span)
    states, _ = extract_states(lm, texts, spans, ("query_item",), batch_size, progress)
    arr = states["query_item"]
    return arr.reshape(len(items), len(CARRIERS), *arr.shape[1:])


# ---------------------------------------------------------------------------
# The cache (scripts/run_neutral.py writes it; analyses read it)
# ---------------------------------------------------------------------------


def neutral_items() -> list[str]:
    """Every item of every bank (Exp 1 and each Exp 2 domain), sorted, before any filter."""
    from icl_geometry.tasks.prompts import load_domains

    domains = load_domains()
    paths = [domains["exp1"]["items"]] + [s["items"] for s in domains["exp2"].values()]
    items: list[str] = []
    for p in paths:
        items += list(pd.read_csv(io.REPO_ROOT / p, dtype={"item": str}).item)
    return sorted(set(items))


def neutral_cache_dir(model: str, items: list[str] | None = None) -> Path:
    """data/cache/<model>/neutral_<hash>; the hash covers the item list and the carriers."""
    items = neutral_items() if items is None else items
    h = hashlib.sha256(json.dumps([items, list(CARRIERS)]).encode()).hexdigest()[:12]
    return io.activation_dir(model, f"neutral_{h}")


def find_neutral_cache(model: str) -> Path:
    """The neutral cache for the current item banks and carriers. Refuses to fall back to
    another `neutral_*` cache (e.g. one left from an earlier item list; review A5)."""
    d = neutral_cache_dir(model)
    if (d / "states.npy").exists():
        return d
    others = sorted(p.name for p in d.parent.glob("neutral_*")) if d.parent.exists() else []
    raise FileNotFoundError(
        f"no neutral cache for the current item banks: expected {io.rel_path(d)} "
        f"(found {others or 'none'}); run scripts/run_neutral.py --model {model}")
