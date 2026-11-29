"""Demo-item states (T-027) and the new prompt sets (no-demo baseline, fixed contexts).

The model tests use the `tiny` fixture (conftest.py), so they check positions and bookkeeping
exactly without downloading Qwen weights.
"""

import numpy as np
import pytest
import torch

from icl_geometry import io
from icl_geometry.behavior.scoring import demo_contexts, demo_spans, score_records
from icl_geometry.models.loading import forward_with_states
from icl_geometry.tasks.prompts import PromptConfig, generate
from icl_geometry.tasks.tokenization import last_token_indices

CATS = ["bird", "tool"]


def exp1_records(**kw):
    cfg = PromptConfig(name="t", experiment="exp1", split="val", categories=CATS, m=[2],
                       label_sets=["foo_bar"], n_demo_sets=2, n_orders=1, **kw)
    return generate(cfg)


def test_demo_spans_cover_the_demo_items():
    for r in exp1_records()[:6]:
        spans = demo_spans(r)
        assert [r["text"][s:e] for s, e in spans] == [d["item"] for d in r["demos"]]


def test_demo_spans_with_an_explicit_rule_header():
    cfg = PromptConfig(name="t", experiment="exp2", split="val", m=[2], domains=["numbers"],
                       n_demo_sets=1, n_orders=1, conditions=["explicit_rule"])
    r = generate(cfg)[0]
    assert r["text"].startswith("Rule:")
    assert [r["text"][s:e] for s, e in demo_spans(r)] == [d["item"] for d in r["demos"]]


def test_fixed_context_sets_use_every_remaining_item():
    one = exp1_records()
    every = exp1_records(n_queries_per_class=-1)
    # same demo contexts, many more queries per context
    ctx = lambda recs: {tuple((d["item"], d["label"]) for d in r["demos"]) for r in recs}  # noqa: E731
    assert ctx(one) == ctx(every)
    assert len(every) > 3 * len(one)
    for r in every:
        assert r["query_item"] not in {d["item"] for d in r["demos"]}
    cfg = PromptConfig(name="t", experiment="exp2", split="val", m=[2], domains=["numbers"],
                       n_demo_sets=1, n_orders=1, n_queries_per_cell=-1)
    recs = generate(cfg)
    by_ctx = {}
    for r in recs:
        by_ctx.setdefault(tuple(d["item"] for d in r["demos"]), set()).add(r["query_item"])
    assert min(len(v) for v in by_ctx.values()) > 4  # more than one query per cell


def test_nodemo_set():
    recs = generate(PromptConfig(name="t", experiment="nodemo", split="val",
                                 domains=["numbers"]))
    assert recs and all(r["demos"] == [] and r["text"] == f"{r['query_item']} ->"
                        for r in recs)
    banks = {r["domain"] for r in recs}
    assert banks == {None, "numbers"}


@pytest.mark.parametrize("name", ["exp1_prelim_val", "exp2_main_val"])
def test_existing_prompt_sets_are_unchanged(name):
    """The generator changes must not alter prompt sets that runs and caches point to."""
    path = io.REPO_ROOT / "data" / "prompts" / f"{name}.jsonl"
    if not path.exists():
        pytest.skip("prompt set not generated here")
    recs = generate(PromptConfig.from_yaml(io.REPO_ROOT / "configs" / "prompts" / f"{name}.yaml"))
    assert io.prompt_set_hash(recs) == io.prompt_set_hash(io.read_jsonl(path))


def test_contexts_are_shared_by_prompts_with_the_same_demos(tiny):
    recs = exp1_records()
    idx, ctx, first = demo_contexts(tiny.tokenizer, recs)
    distinct = {tuple((d["item"], d["label"]) for d in r["demos"]) for r in recs}
    assert len(first) == len(distinct) < len(recs)
    assert sum(i is not None for i in idx) == len(first)
    for r, c in zip(recs, ctx, strict=True):
        f = recs[first[c]]
        assert [(d["item"], d["label"]) for d in r["demos"]] == \
            [(d["item"], d["label"]) for d in f["demos"]]


def test_demo_states_match_a_direct_forward_pass(tiny):
    recs = exp1_records()
    keep = [0, 2, 3]
    df, st = score_records(tiny, recs, batch_size=3, calibrate=False,
                           positions=("query_item", "decision", "demo_items"),
                           demo_state_idx=keep)
    d = st["demo_items"]
    assert d.state_indices == keep and d.states.shape[1:] == (3, tiny.d_model)
    assert len(d.index) == d.states.shape[0] == d.index.context.nunique() * 4
    ctx_of = dict(zip(d.contexts.prompt_id, d.contexts.context, strict=True))
    for i in (0, len(recs) - 1):
        r = recs[i]
        ids, didx = last_token_indices(tiny.tokenizer, r["text"], demo_spans(r))
        _, states = forward_with_states(tiny, torch.tensor([ids]))
        rows = d.index[d.index.context == ctx_of[r["prompt_id"]]].sort_values("k")
        assert list(rows["item"]) == [x["item"] for x in r["demos"]]
        for k, row in enumerate(rows.row):
            np.testing.assert_allclose(d.states[row].astype(np.float32),
                                       states[0, didx[k], keep].numpy(), atol=5e-3, rtol=5e-3)
        # the per-prompt positions are unchanged by the new option
        np.testing.assert_allclose(st["decision"][i].astype(np.float32),
                                   states[0, -1].numpy(), atol=5e-3, rtol=5e-3)


def test_demo_states_round_trip_through_the_cache(tiny, tmp_path):
    recs = exp1_records()
    _, st = score_records(tiny, recs, batch_size=4, calibrate=False,
                          positions=("query_item", "demo_items"))
    w = io.ActivationWriter(tmp_path / "c", [r["prompt_id"] for r in recs], ["query_item"],
                            tiny.n_layers + 1, tiny.d_model)
    w.write(list(range(len(recs))), "query_item", st["query_item"])
    d = st["demo_items"]
    w.write_demo_states(d.states, d.index, d.contexts, d.state_indices)
    out = w.close()
    states, index, contexts, keep = io.load_demo_states(out)
    np.testing.assert_array_equal(states, d.states)
    assert keep == list(range(tiny.n_layers + 1)) and len(contexts) == len(recs)
    assert index.equals(d.index)


def test_token_logits_match_the_model_output(tiny):
    """Identity lens at the last block (state n_layers) gives the model's own logits."""
    from icl_geometry.lens.jlens_wrapper import Lens
    from icl_geometry.lens.readout import token_logits

    recs = exp1_records()[:5]
    _, st = score_records(tiny, recs, batch_size=5, calibrate=False, positions=("decision",))
    last = tiny.n_layers - 1
    lens = Lens("tiny", {last: torch.eye(tiny.d_model)}, 0, identity=True)
    ids = [tiny.tokenizer.encode(w)[0] for w in (" foo", " bar")]
    got = token_logits(tiny, lens, st["decision"], [last], ids)
    for i, r in enumerate(recs):
        enc = tiny.tokenizer(r["text"], return_tensors="pt").input_ids
        with torch.no_grad():
            logits = tiny.model(enc).logits[0, -1, ids].numpy()
        np.testing.assert_allclose(got[i, 0], logits, atol=2e-2, rtol=2e-2)


def test_demo_state_indices_config():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_behavior",
                                                  io.REPO_ROOT / "scripts" / "run_behavior.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    assert rb.demo_state_indices("all", 25) is None and rb.demo_state_indices(None, 25) is None
    assert rb.demo_state_indices("step:2", 33) == list(range(0, 33, 2))
    assert rb.demo_state_indices("step:5", 25) == [0, 5, 10, 15, 20, 24]
    assert rb.demo_state_indices([3, 1], 25) == [1, 3]


def test_lens_codes_on_the_tiny_model(tiny):
    from icl_geometry.lens.codes import item_codes, lens_scores
    from icl_geometry.lens.jlens_wrapper import Lens

    torch.manual_seed(1)
    H = torch.randn(12, tiny.d_model)
    ids = [tiny.tokenizer.encode(w)[0] for w in (" dog", " cat", " tree", " house", " car")]
    eye = Lens("tiny", {1: torch.eye(tiny.d_model)}, 0, identity=True)
    # identity lens: scores are the unembedding of the normed state
    with torch.no_grad():
        direct = tiny.model.lm_head(tiny.model.model.norm(H))[:, ids].numpy()
    np.testing.assert_allclose(lens_scores(tiny, eye, H, 1, ids), direct, atol=1e-4)
    out = item_codes(tiny, eye, H, 1, vocab=ids, concepts=ids, k=3)
    assert out["recon"].shape == (12, tiny.d_model) and out["atoms"].shape == (12, 3)
    assert set(np.unique(out["atoms"])) <= set(ids) | {-1}
    assert np.allclose(out["scores"].mean(1), 0, atol=1e-5)
    assert 0 < float(out["variance_explained"]) <= 1
