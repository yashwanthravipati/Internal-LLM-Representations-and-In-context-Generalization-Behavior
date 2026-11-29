"""Deterministic prompt generation for Exp 1 (category pairs) and Exp 2 (crossed domains).

Held-out discipline (D-009): every item gets a fixed `split` (val/test) by a stratified,
hash-based rule within its category (Exp 1) or crossed cell (Exp 2). A prompt set draws demos
and queries from a single split, so layer/hyperparameter selection (val) and headline numbers
(test) never share items. Within a prompt, the query is never one of the demos. Because the split
is computed per bank after the confidence filter, the same string can be val in one bank (or
under one threshold) and test in another; such items are dropped from the test split everywhere
(`val_items_anywhere`; review A2, D-009 update 2026-11-29), so no test prompt contains an item
that any val set could contain.

Exp 2 demos are balanced on the uncued attribute: each label gets m demos, half from each
value of the uncued attribute, so m must be even. Conditions:
  main          labels follow the cued attribute
  random_label  the same demo items, labels permuted so neither attribute predicts them. At
                m = 2 (one demo per cell) the only such labelling is the XOR of the two
                attributes, so there the control is a consistent but implausible rule rather
                than noise (a design property, review D).
  explicit_rule main demos plus a stated rule before them
  ambiguous     cued and uncued attributes perfectly confounded in the demos (T-050)
  swapped_cue   the main demos in the same order, relabelled by the *other* attribute: a main
                prompt cued on the uncued attribute with exactly the same items (valid because
                main demos are balanced over all four cells). Its `cued_attr` is that other
                attribute. The source of the "other cue" patching test (T-044, review C2).

Fixed-context sets (T-027): `n_queries_per_class` (Exp 1) or `n_queries_per_cell` (Exp 2) = -1
makes every split item not used as a demo a query of each demo context, so in-context geometry
can be measured over many items under one context (as in Kirsanov et al. 2025).

`order_design: balanced` (Exp 1; D-010 updates 2026-11-28 and 2026-11-29): instead of a random
permutation per demo set, the demos follow a fixed list of class-position patterns (which
positions hold the pair's first category), the same list for every pair **and for every label
set and label map**. The list is closed under complement, so both directions of a pair see the
same label sequences, and because every (label set, label map) uses the whole list, each label
word appears with every sequence equally often: the demo pattern is crossed with the label word.
Each pattern is used for one even and one odd demo set, so the two halves of the split-half
reliability see the same mix. Items keep a random order within the pattern. At m = 2 there are
three complement pairs (alternating, blocked, other), so full crossing needs n_demo_sets * n_orders
to be a multiple of 12 (D-010: 12 demo sets, 48 prompts per task direction). T-026 found that the
label sequence drives much of the error at small m, and the model has strong label-word priors,
so both must be balanced.

`order_design: patch_pairs` (Exp 1, T-044): for every demo set and query, two prompts with the
same demos and labels: a target whose labels alternate so that the correct answer breaks the
alternation (the query's class at positions 2, 4, ..., 2m) and a source with a non-alternating
order that also ends on the correct label (positions 1 .. m - 1 and 2m), so recency is matched.
They share `pair_id`; `order_role` is "target" or "source". For the order-patching test.

`experiment: nodemo` (T-027): every split item alone in the query format after a short neutral
prefix ("Next line:\nstork ->"), no demos, for a baseline of the query-item states in the prompt
format. The prefix keeps the item off token 0, Qwen's attention-sink position (D-011; review A3);
with the arrow template the text equals the fourth neutral carrier, so these states should match
that carrier's cached neutral states up to fp16 rounding. Its labels are placeholders; only the
states matter.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from icl_geometry.io import REPO_ROOT
from icl_geometry.tasks.templates import TEMPLATES

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
SPLIT_SALT = "icl-geometry-split-v1"


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _item_hash(item: str) -> int:
    return int(hashlib.sha256(f"{SPLIT_SALT}:{item}".encode()).hexdigest()[:12], 16)


def assign_splits(df: pd.DataFrame, strata: list[str], val_frac: float = 0.4) -> pd.Series:
    """Stratified hash split: within each stratum, items sorted by a salted hash; the first
    round(val_frac * n) are 'val', the rest 'test'. Stable across runs and machines."""
    out = pd.Series("test", index=df.index, dtype=object)
    for _, g in df.groupby(strata):
        order = sorted(g.index, key=lambda i: _item_hash(str(df.at[i, "item"])))
        n_val = int(round(val_frac * len(order)))
        out.loc[order[:n_val]] = "val"
    return out


@functools.cache
def val_items_anywhere(val_frac: float = 0.4) -> frozenset[str]:
    """Every item string that is 'val' in some bank (Exp 1 categories, each Exp 2 domain) under
    some confidence threshold. The knowledge filter is not applied: it removes items after the
    split and never moves one, so it cannot create a val item."""
    domains = load_domains()
    banks = [(domains["exp1"]["items"], ["category"])]
    banks += [(s["items"], list(s["attributes"])) for s in domains["exp2"].values()]
    out: set[str] = set()
    for path, strata in banks:
        df = pd.read_csv(REPO_ROOT / path, dtype={"item": str})
        for a in strata:
            df[a] = df[a].astype(str)
        for conf in CONFIDENCE_RANK:
            d = _filter_conf(df, conf)
            out |= set(d.item[assign_splits(d, strata, val_frac) == "val"])
    return frozenset(out)


def _drop_val_elsewhere(df: pd.DataFrame, val_frac: float) -> pd.DataFrame:
    """Drops test items that are val somewhere else (see the module docstring)."""
    leak = df.split.eq("test") & df.item.isin(val_items_anywhere(val_frac))
    return df[~leak.to_numpy()]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class PromptConfig:
    name: str
    experiment: str  # exp1 | exp2
    split: str  # val | test
    template: str = "arrow"
    seed: int = 0
    min_confidence: str = "high"
    val_frac: float = 0.4
    m: list[int] = field(default_factory=lambda: [2, 4, 8])
    label_sets: list[str] = field(default_factory=lambda: ["foo_bar", "zip_zap"])
    label_maps: list[int] = field(default_factory=lambda: [0, 1])
    n_demo_sets: int = 4
    n_orders: int = 3
    conditions: list[str] = field(default_factory=lambda: ["main"])
    # exp1
    categories: list[str] | None = None
    max_pairs: int | None = None
    n_queries_per_class: int = 1  # -1: every item not used as a demo
    order_design: str = "random"  # random | balanced | patch_pairs (see the module docstring)
    # exp2
    domains: list[str] | None = None
    n_queries_per_cell: int = 1  # -1: every item not used as a demo
    # nodemo: which item banks to include
    nodemo_banks: list[str] = field(default_factory=lambda: ["exp1", "exp2"])
    nodemo_prefix: str = "Next line:\n"  # keeps the item off token 0 (D-011)
    min_confidence_by_domain: dict[str, str] = field(default_factory=dict)
    # zero-shot knowledge filter (T-013): short model name, e.g. "qwen3.5-2b-base"; None = off
    knowledge: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> PromptConfig:
        return cls(**yaml.safe_load(Path(path).read_text()))


def load_domains() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "domains.yaml").read_text())


def _filter_conf(df: pd.DataFrame, min_conf: str) -> pd.DataFrame:
    keep = df.confidence.map(CONFIDENCE_RANK) >= CONFIDENCE_RANK[min_conf]
    return df[keep]


def knowledge_table(model_short: str) -> pd.DataFrame:
    """Validity table written by scripts/run_knowledge.py (T-013)."""
    return pd.read_parquet(REPO_ROOT / "data" / "items" / f"knowledge_{model_short}.parquet")


def _filter_knowledge(df: pd.DataFrame, cfg: PromptConfig, bank: str) -> pd.DataFrame:
    """Keep items the model `cfg.knowledge` classifies correctly zero-shot on every attribute of
    this bank (the D-020 rule, column `pass`). Call it after `assign_splits`, so the filter can
    remove items but never move one between val and test. Banks without rows in the table
    (numbers, the knowledge-free control) are left as they are."""
    if cfg.knowledge is None:
        return df
    table = knowledge_table(cfg.knowledge)
    table = table[table.bank == bank]
    if table.empty:
        return df
    ok = table.groupby("item")["pass"].all()
    missing = sorted(set(df.item) - set(ok.index))
    if missing:
        raise ValueError(f"knowledge table for {cfg.knowledge} lacks {len(missing)} {bank} "
                         f"items (e.g. {missing[:3]}); rerun scripts/run_knowledge.py")
    return df[df.item.map(ok).to_numpy()]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _labels(domains: dict, label_set: str, label_map: int) -> tuple[str, str]:
    """(label for class/value 0, label for class/value 1); label_map=1 swaps them."""
    a, b = domains["label_sets"][label_set]
    return (a, b) if label_map == 0 else (b, a)


def _rng(seed: int, *keys: Any) -> np.random.Generator:
    h = hashlib.sha256(repr((seed,) + keys).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _orders(rng: np.random.Generator, n: int, n_orders: int) -> list[list[int]]:
    """n_orders distinct permutations of range(n) (fewer if n! < n_orders)."""
    perms: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    limit = 1
    for k in range(2, n + 1):
        limit *= k
    while len(perms) < min(n_orders, limit):
        p = tuple(int(x) for x in rng.permutation(n))
        if p not in seen:
            seen.add(p)
            perms.append(list(p))
    return perms


def balanced_patterns(seed: int, m: int, n: int) -> list[tuple[int, ...]]:
    """n class-position patterns for 2m demos (1 = a demo of the pair's first category), the
    same for every pair: each drawn pattern comes with its complement, and the complement pairs
    are cycled in a fixed random order, so sequences are as evenly represented as n allows."""
    if n % 2:
        raise ValueError("order_design 'balanced' needs an even number of pattern slots")
    reps = [p for p in itertools.product((0, 1), repeat=2 * m) if sum(p) == m and p[0] == 1]
    rng = _rng(seed, "patterns", m)
    reps = [reps[i] for i in rng.permutation(len(reps))]
    out: list[tuple[int, ...]] = []
    for j in range(n // 2):
        p = reps[j % len(reps)]
        out += [p, tuple(1 - b for b in p)]
    return [out[i] for i in rng.permutation(n)]


def patch_pair_pattern(role: str, m: int) -> tuple[int, ...]:
    """Positions of the query's class (1) for the order-patching pairs: "target" alternates and
    ends on the query's class (the answer breaks the alternation); "source" does not alternate
    and also ends on it."""
    if m < 2:
        raise ValueError("order patching pairs need m >= 2")
    if role == "target":
        return tuple(int(k % 2 == 1) for k in range(2 * m))
    return tuple(int(k < m - 1 or k == 2 * m - 1) for k in range(2 * m))


def _pattern_order(pattern: tuple[int, ...], m: int) -> list[int]:
    """Indices into demos = [m first-category demos, m second-category demos] that put the
    first category at the pattern's 1s, keeping each category's own (random) order."""
    ia, ib, order = 0, m, []
    for bit in pattern:
        if bit:
            order.append(ia)
            ia += 1
        else:
            order.append(ib)
            ib += 1
    return order


# ---------------------------------------------------------------------------
# Exp 1
# ---------------------------------------------------------------------------


def exp1_items(cfg: PromptConfig, domains: dict) -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / domains["exp1"]["items"], dtype={"item": str})
    df = _filter_conf(df, cfg.min_confidence).copy()
    df["split"] = assign_splits(df, ["category"], cfg.val_frac)
    df = _drop_val_elsewhere(df, cfg.val_frac)
    return _filter_knowledge(df, cfg, "categories")


def generate_exp1(cfg: PromptConfig, domains: dict) -> list[dict]:
    template = TEMPLATES[cfg.template]
    items = exp1_items(cfg, domains)
    items = items[items.split == cfg.split]
    by_cat = {c: list(g.item) for c, g in items.groupby("category")}
    sup = items.groupby("category").superordinate.first().to_dict()
    cats = sorted(cfg.categories or by_cat)
    pairs = list(itertools.combinations(cats, 2))
    if cfg.max_pairs is not None and len(pairs) > cfg.max_pairs:
        idx = _rng(cfg.seed, "pairs").choice(len(pairs), cfg.max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(idx)]
    if cfg.order_design not in ("random", "balanced", "patch_pairs"):
        raise ValueError(f"unknown order_design {cfg.order_design!r}")
    half = (cfg.n_demo_sets + 1) // 2
    n_slots = half * cfg.n_orders  # per (label set, label map): every combo uses the same list
    patterns = ({m: balanced_patterns(cfg.seed, m, n_slots) for m in cfg.m}
                if cfg.order_design == "balanced" else {})
    records = []
    for (ca, cb), m, ls, lm in itertools.product(pairs, cfg.m, cfg.label_sets, cfg.label_maps):
        if min(len(by_cat[ca]), len(by_cat[cb])) <= m:
            continue  # not enough items for m demos plus a held-out query
        la, lb = _labels(domains, ls, lm)
        for ds in range(cfg.n_demo_sets):
            rng = _rng(cfg.seed, "exp1", ca, cb, m, ls, lm, ds)
            pa = [str(x) for x in rng.permutation(by_cat[ca])]
            pb = [str(x) for x in rng.permutation(by_cat[cb])]
            demos = [(x, la, ca) for x in pa[:m]] + [(x, lb, cb) for x in pb[:m]]
            nq = None if cfg.n_queries_per_class < 0 else m + cfg.n_queries_per_class
            queries = [(x, ca, la, lb) for x in pa[m:nq]] + [(x, cb, lb, la) for x in pb[m:nq]]
            if cfg.order_design == "patch_pairs":
                # one order per (query, role): the pattern is defined relative to the query's class
                jobs = []
                for query in queries:
                    for oi, role in enumerate(("target", "source")):
                        bits = patch_pair_pattern(role, m)
                        pat = bits if query[1] == ca else tuple(1 - x for x in bits)
                        jobs.append((oi, _pattern_order(pat, m), [query],
                                     {"pair_id": f"{ca}|{cb}|{m}|{ls}|{lm}|{ds}|{query[0]}",
                                      "order_role": role}))
            else:
                if cfg.order_design == "balanced":
                    orders = [_pattern_order(
                        patterns[m][(ds // 2) * cfg.n_orders + oi], m)
                        for oi in range(cfg.n_orders)]
                else:
                    orders = _orders(rng, len(demos), cfg.n_orders)
                jobs = [(oi, order, queries, {}) for oi, order in enumerate(orders)]
            for oi, order, job_queries, extra in jobs:
                d = [demos[i] for i in order]
                for q, qcat, correct, incorrect in job_queries:
                    for cond in cfg.conditions:
                        dd = d
                        if cond == "random_label":
                            dd = _permute_labels(d, rng)
                        elif cond != "main":
                            raise ValueError(f"exp1 condition {cond!r} not supported")
                        text, span = template.render([(x, lbl) for x, lbl, _ in dd], q)
                        records.append({
                            "experiment": "exp1", "domain": None,
                            "category_pair": [ca, cb], "superordinates": [sup[ca], sup[cb]],
                            "related": sup[ca] == sup[cb],
                            "cued_attr": None, "uncued_attr": None,
                            "m": m, "label_set": ls, "label_map": lm,
                            "demos": [{"item": x, "label": lbl, "category": c}
                                      for x, lbl, c in dd],
                            "query_item": q, "query_attrs": {"category": qcat},
                            "congruent": None, "condition": cond,
                            "correct_label": correct, "incorrect_label": incorrect,
                            "template_id": cfg.template, "demo_set": ds, "order": oi,
                            "seed": cfg.seed, "split": cfg.split, "text": text,
                            "query_span": list(span), **extra,
                        })
    return records


def _permute_labels(demos: list[tuple], rng: np.random.Generator) -> list[tuple]:
    """Shuffle labels across demos (label counts preserved)."""
    labels = [d[1] for d in demos]
    perm = rng.permutation(len(labels))
    return [(d[0], labels[p]) + tuple(d[2:]) for d, p in zip(demos, perm, strict=True)]


# ---------------------------------------------------------------------------
# Exp 2
# ---------------------------------------------------------------------------


def exp2_items(cfg: PromptConfig, domains: dict, domain: str) -> pd.DataFrame:
    spec = domains["exp2"][domain]
    attrs = list(spec["attributes"])
    df = pd.read_csv(REPO_ROOT / spec["items"], dtype={"item": str})
    for a in attrs:
        df[a] = df[a].astype(str)
    df = _filter_conf(df, cfg.min_confidence_by_domain.get(domain, cfg.min_confidence)).copy()
    df["split"] = assign_splits(df, attrs, cfg.val_frac)
    df = _drop_val_elsewhere(df, cfg.val_frac)
    return _filter_knowledge(df, cfg, domain)


def _random_label_demos(demos, attrs, rng, max_tries: int = 200):
    """Permute labels until neither attribute predicts them better than chance (each attribute
    value gets each label equally often). Falls back to the closest permutation found."""
    best, best_score = demos, None
    for _ in range(max_tries):
        cand = _permute_labels(demos, rng)
        score = 0
        for k in range(len(attrs)):
            for v in {d[2 + k] for d in cand}:
                labs = [d[1] for d in cand if d[2 + k] == v]
                score += abs(sum(lbl == cand[0][1] for lbl in labs) - len(labs) / 2)
        if best_score is None or score < best_score:
            best, best_score = cand, score
        if score == 0:
            break
    return best


def generate_exp2(cfg: PromptConfig, domains: dict) -> list[dict]:
    template = TEMPLATES[cfg.template]
    records = []
    for domain in cfg.domains or list(domains["exp2"]):
        spec = domains["exp2"][domain]
        attrs = list(spec["attributes"])
        df = exp2_items(cfg, domains, domain)
        df = df[df.split == cfg.split]
        values = {a: [str(v) for v in spec["attributes"][a]["values"]] for a in attrs}
        cells = {(r[attrs[0]], r[attrs[1]]): [] for _, r in df.iterrows()}
        for _, r in df.iterrows():
            cells[(r[attrs[0]], r[attrs[1]])].append(r["item"])
        for cued_i, m, ls, lm in itertools.product((0, 1), cfg.m, cfg.label_sets,
                                                   cfg.label_maps):
            if m % 2:
                raise ValueError("exp2 requires even m (demos balanced on the uncued attribute)")
            cued, uncued = attrs[cued_i], attrs[1 - cued_i]
            labs = _labels(domains, ls, lm)
            label_of = dict(zip(values[cued], labs, strict=True))
            label_of_uncued = dict(zip(values[uncued], labs, strict=True))
            for ds in range(cfg.n_demo_sets):
                rng = _rng(cfg.seed, "exp2", domain, cued, m, ls, lm, ds)
                pools = {c: [str(x) for x in rng.permutation(v)] for c, v in cells.items()}

                def cell(vc, vu, cued=cued, attrs=attrs):
                    return (vc, vu) if cued == attrs[0] else (vu, vc)

                # main demos: per cued value, m/2 from each uncued value
                demo_items, used = [], set()
                ok = True
                for vc in values[cued]:
                    for vu in values[uncued]:
                        pool = pools.get(cell(vc, vu), [])
                        if len(pool) < m // 2 + 1:
                            ok = False
                        demo_items += [(x, vc, vu) for x in pool[: m // 2]]
                        used.update(pool[: m // 2])
                if not ok:
                    continue  # cell too small for m demos plus a query
                # one query per cell (2 congruent, 2 incongruent)
                queries = []
                for vc in values[cued]:
                    for vu in values[uncued]:
                        rest = [x for x in pools[cell(vc, vu)] if x not in used]
                        nq = None if cfg.n_queries_per_cell < 0 else cfg.n_queries_per_cell
                        queries += [(x, vc, vu) for x in rest[:nq]]
                base = [(x, label_of[vc], vc, vu) for x, vc, vu in demo_items]
                # ambiguous: m demos per label from the two "diagonal" cells only
                amb_demos = None
                if "ambiguous" in cfg.conditions:
                    amb_demos = []
                    query_items = {q[0] for q in queries}
                    for k, vc in enumerate(values[cued]):
                        vu = values[uncued][k]
                        pool = [x for x in pools[cell(vc, vu)] if x not in query_items]
                        if len(pool) >= m:
                            amb_demos += [(x, label_of[vc], vc, vu) for x in pool[:m]]
                        else:
                            amb_demos = None
                            break
                for oi, order in enumerate(_orders(rng, len(base), cfg.n_orders)):
                    for cond in cfg.conditions:
                        header = None
                        rule, other = cued, uncued  # the attribute the labels follow
                        if cond == "main":
                            d = [base[i] for i in order]
                        elif cond == "swapped_cue":
                            # same items and order, labels by the other attribute; tuples
                            # stay (item, label, value of cued, value of uncued)
                            d = [(x, label_of_uncued[vu], vc, vu)
                                 for x, _, vc, vu in (base[i] for i in order)]
                            rule, other = uncued, cued
                        elif cond == "random_label":
                            d = _random_label_demos([base[i] for i in order], [cued, uncued],
                                                    rng)
                        elif cond == "explicit_rule":
                            d = [base[i] for i in order]
                            v0, v1 = values[cued]
                            header = (f"Rule: label by {cued.replace('_', ' ')}. "
                                      f"{v0} ->{label_of[v0]}, {v1} ->{label_of[v1]}.\n\n")
                        elif cond == "ambiguous":
                            if amb_demos is None:
                                continue
                            d = [amb_demos[i] for i in _orders(rng, len(amb_demos), 1)[0]]
                        else:
                            raise ValueError(f"unknown condition {cond!r}")
                        for q, qc, qu in queries:
                            # congruent: both rules give the same label. Under the cued rule the
                            # label is label_of[qc]; under the uncued rule (value index aligned
                            # with label index) it is labs[values[uncued].index(qu)].
                            congruent = values[cued].index(qc) == values[uncued].index(qu)
                            text, span = template.render([(x, lbl) for x, lbl, *_ in d], q,
                                                         header=header)
                            correct = label_of[qc] if rule == cued else label_of_uncued[qu]
                            incorrect = labs[1 - labs.index(correct)]
                            records.append({
                                "experiment": "exp2", "domain": domain,
                                "category_pair": None, "superordinates": None, "related": None,
                                "cued_attr": rule, "uncued_attr": other,
                                "m": m, "label_set": ls, "label_map": lm,
                                "demos": [{"item": x, "label": lbl, cued: vc, uncued: vu}
                                          for x, lbl, vc, vu in d],
                                "query_item": q, "query_attrs": {cued: qc, uncued: qu},
                                "congruent": bool(congruent), "condition": cond,
                                "correct_label": correct, "incorrect_label": incorrect,
                                "template_id": cfg.template, "demo_set": ds, "order": oi,
                                "seed": cfg.seed, "split": cfg.split, "text": text,
                                "query_span": list(span),
                            })
    return records


# ---------------------------------------------------------------------------
# No-demo baseline
# ---------------------------------------------------------------------------


def generate_nodemo(cfg: PromptConfig, domains: dict) -> list[dict]:
    template = TEMPLATES[cfg.template]
    la, lb = _labels(domains, cfg.label_sets[0], 0)
    records = []

    def record(item, attrs, domain, superordinate=None):
        text, span = template.render([], item, header=cfg.nodemo_prefix)
        return {"experiment": "nodemo", "domain": domain, "category_pair": None,
                "superordinates": None if superordinate is None else [superordinate],
                "related": None, "cued_attr": None, "uncued_attr": None, "m": 0,
                "label_set": cfg.label_sets[0], "label_map": 0, "demos": [],
                "query_item": item, "query_attrs": attrs, "congruent": None,
                "condition": "no_demo", "correct_label": la, "incorrect_label": lb,
                "template_id": cfg.template, "demo_set": 0, "order": 0, "seed": cfg.seed,
                "split": cfg.split, "text": text, "query_span": list(span)}

    if "exp1" in cfg.nodemo_banks:
        items = exp1_items(cfg, domains)
        for r in items[items.split == cfg.split].itertuples():
            records.append(record(str(r.item), {"category": r.category}, None, r.superordinate))
    if "exp2" in cfg.nodemo_banks:
        for domain in cfg.domains or list(domains["exp2"]):
            attrs = list(domains["exp2"][domain]["attributes"])
            df = exp2_items(cfg, domains, domain)
            for _, r in df[df.split == cfg.split].iterrows():
                records.append(record(str(r["item"]), {a: r[a] for a in attrs}, domain))
    return records


def generate(cfg: PromptConfig) -> list[dict]:
    domains = load_domains()
    if cfg.experiment == "exp1":
        recs = generate_exp1(cfg, domains)
    elif cfg.experiment == "exp2":
        recs = generate_exp2(cfg, domains)
    elif cfg.experiment == "nodemo":
        recs = generate_nodemo(cfg, domains)
    else:
        raise ValueError(cfg.experiment)
    for i, r in enumerate(recs):
        r["prompt_id"] = f"{cfg.name}-{i:06d}"
    return recs
