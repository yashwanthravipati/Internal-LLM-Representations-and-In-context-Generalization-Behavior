from collections import Counter

import pandas as pd
import pytest

from icl_geometry.tasks.prompts import PromptConfig, assign_splits, generate, load_domains


@pytest.fixture(scope="module")
def exp2_recs():
    cfg = PromptConfig(name="t2", experiment="exp2", split="test", m=[2, 4], n_demo_sets=2,
                       n_orders=2, conditions=["main", "random_label", "explicit_rule",
                                               "ambiguous"],
                       domains=["countries", "numbers", "words"])
    return cfg, generate(cfg)


@pytest.fixture(scope="module")
def exp1_recs():
    cfg = PromptConfig(name="t1", experiment="exp1", split="val", m=[1, 2], n_demo_sets=2,
                       n_orders=2, categories=["mammal", "bird", "fruit", "vehicle"],
                       conditions=["main", "random_label"])
    return cfg, generate(cfg)


def test_query_never_in_demos(exp1_recs, exp2_recs):
    for _, recs in (exp1_recs, exp2_recs):
        assert recs
        for r in recs:
            assert r["query_item"] not in {d["item"] for d in r["demos"]}
            s, e = r["query_span"]
            assert r["text"][s:e] == r["query_item"]


def test_exp2_demos_balanced_on_uncued(exp2_recs):
    _, recs = exp2_recs
    for r in recs:
        if r["condition"] not in ("main", "explicit_rule"):
            continue
        cued, uncued = r["cued_attr"], r["uncued_attr"]
        # each label has m demos, half from each uncued value
        by_label = Counter((d["label"], d[uncued]) for d in r["demos"])
        assert set(by_label.values()) == {r["m"] // 2}
        assert len(by_label) == 4
        # labels follow the cued attribute
        lab_of = {}
        for d in r["demos"]:
            assert lab_of.setdefault(d[cued], d["label"]) == d["label"]
        assert r["correct_label"] == lab_of[r["query_attrs"][cued]]
        assert r["incorrect_label"] != r["correct_label"]


def test_exp2_congruency_logic(exp2_recs):
    cfg, recs = exp2_recs
    domains = load_domains()
    for r in recs:
        spec = domains["exp2"][r["domain"]]["attributes"]
        cued, uncued = r["cued_attr"], r["uncued_attr"]
        ic = [str(v) for v in spec[cued]["values"]].index(r["query_attrs"][cued])
        iu = [str(v) for v in spec[uncued]["values"]].index(r["query_attrs"][uncued])
        assert r["congruent"] == (ic == iu)
    # queries are balanced 2 congruent : 2 incongruent per demo set
    c = Counter(r["congruent"] for r in recs if r["condition"] == "main")
    assert c[True] == c[False]


def test_random_label_breaks_both_rules(exp2_recs):
    _, recs = exp2_recs
    for r in recs:
        if r["condition"] != "random_label":
            continue
        for attr in (r["cued_attr"], r["uncued_attr"]):
            labels_per_value = {}
            for d in r["demos"]:
                labels_per_value.setdefault(d[attr], set()).add(d["label"])
            # no attribute value maps to a single label
            assert all(len(v) == 2 for v in labels_per_value.values())


def test_ambiguous_confounds_attributes(exp2_recs):
    _, recs = exp2_recs
    amb = [r for r in recs if r["condition"] == "ambiguous"]
    assert amb
    for r in amb:
        pairs = {(d[r["cued_attr"]], d[r["uncued_attr"]]) for d in r["demos"]}
        assert len(pairs) == 2  # only the two diagonal cells


def test_label_maps_counterbalanced(exp1_recs):
    _, recs = exp1_recs
    c = Counter((r["label_set"], r["label_map"], r["correct_label"]) for r in recs)
    assert len(c) == 4 * 2  # per label set: both labels correct under both mappings
    assert len(set(c.values())) == 1  # and equally often


def test_deterministic():
    cfg = PromptConfig(name="d", experiment="exp2", split="val", m=[2], n_demo_sets=1,
                       n_orders=1, domains=["numbers"])
    assert generate(cfg) == generate(cfg)


def test_splits_disjoint_and_stable():
    df = pd.DataFrame({"item": [f"x{i}" for i in range(40)], "cat": ["a"] * 20 + ["b"] * 20})
    s1 = assign_splits(df, ["cat"], 0.4)
    s2 = assign_splits(df.sample(frac=1, random_state=1), ["cat"], 0.4).sort_index()
    assert (s1 == s2).all()
    assert (s1[df.cat == "a"] == "val").sum() == 8


def test_val_test_items_disjoint():
    common = dict(experiment="exp2", m=[2], n_demo_sets=2, n_orders=1, domains=["words"])
    val = generate(PromptConfig(name="v", split="val", **common))
    test = generate(PromptConfig(name="t", split="test", **common))
    items = lambda recs: {d["item"] for r in recs for d in r["demos"]} | {  # noqa: E731
        r["query_item"] for r in recs}
    assert not items(val) & items(test)


def test_knowledge_filter_drops_items_without_moving_splits(monkeypatch):
    from icl_geometry.tasks import prompts

    domains = load_domains()
    words = pd.read_csv(prompts.REPO_ROOT / domains["exp2"]["words"]["items"], dtype={"item": str})
    failed = set(words.item[::5])
    table = pd.DataFrame([{"bank": "words", "item": it, "attribute": a,
                           "pass": not (it in failed and a == "category")}
                          for it in words.item for a in ("category", "first_letter")])
    monkeypatch.setattr(prompts, "knowledge_table", lambda model: table)
    off = PromptConfig(name="k", experiment="exp2", split="val", m=[2], n_demo_sets=2, n_orders=1,
                       domains=["words", "numbers"])
    on = PromptConfig(**{**off.__dict__, "knowledge": "fake-model"})
    full, kept = prompts.exp2_items(off, domains, "words"), prompts.exp2_items(on, domains, "words")
    assert set(kept.item) == set(full.item) - failed  # failing one attribute drops the item
    split = full.set_index("item").split
    assert (kept.set_index("item").split == split[kept.item]).all()  # no item changes split
    used = {d["item"] for r in generate(on) for d in r["demos"]} | {
        r["query_item"] for r in generate(on)}
    assert not used & failed
    # numbers has no rows in the table: the knowledge-free control is not filtered
    assert len(prompts.exp2_items(on, domains, "numbers")) == len(
        prompts.exp2_items(off, domains, "numbers"))
    # a stale table (an item of the bank is missing from it) is an error, not a silent keep
    monkeypatch.setattr(prompts, "knowledge_table", lambda model: table.iloc[2:])
    with pytest.raises(ValueError, match="rerun scripts/run_knowledge.py"):
        prompts.exp2_items(on, domains, "words")


def _balanced(**kw):
    from icl_geometry.tasks.prompts import PromptConfig, generate

    cfg = dict(name="b", experiment="exp1", split="test",
               categories=["bird", "tool", "fruit", "vehicle", "mammal"], m=[2, 4],
               label_sets=["foo_bar", "zip_zap"], label_maps=[0, 1], n_demo_sets=12,
               n_orders=1, order_design="balanced")
    return generate(PromptConfig(**(cfg | kw)))


def _seqs(recs, with_label=False):
    from collections import Counter

    from icl_geometry.analysis.order import label_sequence

    out = {}
    for r in recs:
        key = (r["query_attrs"]["category"], tuple(sorted(r["category_pair"])), r["m"])
        seq = label_sequence(r["demos"], r["correct_label"])
        out.setdefault(key, Counter())[(seq, r["correct_label"]) if with_label else seq] += 1
    return out


def test_balanced_orders_give_every_task_the_same_label_sequences():
    recs = _balanced()
    by_task = _seqs(recs)
    for m in (2, 4):
        mixes = [c for (_, _, mm), c in by_task.items() if mm == m]
        assert len(mixes) == 20 and all(c == mixes[0] for c in mixes)  # 10 pairs x 2 directions
        assert sum(mixes[0].values()) == 48  # 12 demo sets x 2 label sets x 2 label maps
    # m = 2: all six sequences occur, equally often
    m2 = next(c for (_, _, mm), c in by_task.items() if mm == 2)
    assert len(m2) == 6 and set(m2.values()) == {8}


def test_balanced_orders_cross_the_label_sequence_with_the_label_word():
    """Review A1: every task direction sees each label sequence with each of the four label
    words equally often, in both halves of the split-half reliability."""
    recs = _balanced()
    for half in (0, 1, None):
        rs = recs if half is None else [r for r in recs if r["demo_set"] % 2 == half]
        by_task = _seqs(rs, with_label=True)
        for m in (2, 4):
            mixes = [c for (_, _, mm), c in by_task.items() if mm == m]
            assert all(c == mixes[0] for c in mixes)
            seqs = {seq for seq, _ in mixes[0]}
            words = {w for _, w in mixes[0]}
            assert words == {" foo", " bar", " zip", " zap"}
            counts = {mixes[0][(sq, w)] for sq in seqs for w in words}
            assert len(counts) == 1 and counts != {0}


def test_balanced_orders_give_both_halves_the_same_label_sequences():
    recs = _balanced()
    halves = [_seqs([r for r in recs if r["demo_set"] % 2 == h]) for h in (0, 1)]
    assert halves[0] == halves[1]


def test_balanced_orders_keep_items_random_within_the_pattern():
    recs = [r for r in _balanced() if r["m"] == 4]
    firsts = {r["demos"][0]["item"] for r in recs if r["category_pair"] == ["bird", "fruit"]}
    assert len(firsts) > 3


def test_balanced_orders_need_an_even_number_of_slots():
    import pytest

    with pytest.raises(ValueError):
        _balanced(label_sets=["foo_bar"], label_maps=[0], n_demo_sets=1)


def test_patch_pairs_share_demos_and_differ_only_in_order():
    from collections import defaultdict

    from icl_geometry.analysis.order import label_sequence, pattern, pattern_answer

    recs = _balanced(order_design="patch_pairs", m=[2, 4], n_demo_sets=2)
    pairs = defaultdict(dict)
    for r in recs:
        pairs[r["pair_id"]][r["order_role"]] = r
    assert all(set(v) == {"target", "source"} for v in pairs.values())
    for v in pairs.values():
        t, s = v["target"], v["source"]
        assert t["query_item"] == s["query_item"] and t["correct_label"] == s["correct_label"]
        assert sorted((d["item"], d["label"]) for d in t["demos"]) == \
            sorted((d["item"], d["label"]) for d in s["demos"])
        st, ss = label_sequence(t["demos"], t["correct_label"]), \
            label_sequence(s["demos"], s["correct_label"])
        assert pattern(st) == "alternating" and pattern_answer(st) == "breaks"
        assert pattern(ss) == "other" and ss[-1] == st[-1] == "1"  # recency matched


def test_test_items_are_never_val_anywhere():
    """Review A2: the split is computed per bank after the confidence filter, so a string can be
    val in one bank or threshold and test in another; such items leave the test split."""
    from icl_geometry.tasks import prompts as P

    domains = P.load_domains()
    val = P.val_items_anywhere(0.4)
    for conf in ("low", "medium", "high"):
        cfg = P.PromptConfig(name="x", experiment="exp1", split="test", min_confidence=conf)
        df = P.exp1_items(cfg, domains)
        assert not set(df.item[df.split == "test"]) & val
        for domain in domains["exp2"]:
            df = P.exp2_items(cfg, domains, domain)
            assert not set(df.item[df.split == "test"]) & val


def test_no_item_is_in_both_a_val_and_a_test_prompt_set():
    import pytest

    from icl_geometry import io

    files = [p for p in sorted((io.REPO_ROOT / "data" / "prompts").glob("*.jsonl"))
             if not any(k in p.name for k in ("knowledge", "pilot", "smoke"))]
    if not files:
        pytest.skip("no prompt sets generated here")
    items = {"val": set(), "test": set()}
    for f in files:
        for r in io.read_jsonl(f):
            items[r["split"]] |= {r["query_item"]} | {d["item"] for d in r["demos"]}
    assert not items["val"] & items["test"]
