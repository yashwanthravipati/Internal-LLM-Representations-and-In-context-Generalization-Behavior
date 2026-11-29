"""Demo-item states (T-027) and the new prompt sets (no-demo baseline, fixed contexts).

The model tests use the `tiny` fixture (conftest.py), so they check positions and bookkeeping
exactly without downloading Qwen weights.
"""

import json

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
    """No demos, and the item never at token 0: the text is the D-011 arrow carrier."""
    from icl_geometry.models.neutral import CARRIERS

    recs = generate(PromptConfig(name="t", experiment="nodemo", split="val",
                                 domains=["numbers"]))
    assert recs and all(r["demos"] == [] and r["text"] == f"Next line:\n{r['query_item']} ->"
                        for r in recs)
    assert all(r["text"] == CARRIERS[3].format(item=r["query_item"]) for r in recs)
    assert all(r["query_span"][0] > 0 for r in recs)
    banks = {r["domain"] for r in recs}
    assert banks == {None, "numbers"}


def test_contexts_split_when_only_the_last_label_differs(tiny):
    """The demo index lists labels, so prompts whose demos differ only in the last label (same
    tokens up to the last demo item) must not share a context."""
    r = exp1_records()[0]
    other = dict(r, prompt_id="x", demos=[dict(d) for d in r["demos"]])
    last = other["demos"][-1]
    last["label"] = r["incorrect_label"] if last["label"] == r["correct_label"] else \
        r["correct_label"]
    from icl_geometry.tasks.templates import TEMPLATES

    other["text"], _ = TEMPLATES[r["template_id"]].render(
        [(d["item"], d["label"]) for d in other["demos"]], r["query_item"])
    _, ctx, first = demo_contexts(tiny.tokenizer, [r, other])
    assert len(first) == 2 and ctx == [0, 1]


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


def test_demo_index_records_token_positions(tiny):
    recs = exp1_records()
    _, st = score_records(tiny, recs, batch_size=4, calibrate=False, positions=("demo_items",))
    d = st["demo_items"]
    ctx_of = dict(zip(d.contexts.prompt_id, d.contexts.context, strict=True))
    for r in recs[:4]:
        _, didx = last_token_indices(tiny.tokenizer, r["text"], demo_spans(r))
        rows = d.index[d.index.context == ctx_of[r["prompt_id"]]].sort_values("k")
        assert list(rows.pos) == didx


def test_streaming_states_to_the_cache_matches_memory(tiny, tmp_path):
    """States written straight into the writer's memmaps during the forward pass equal the
    in-memory path, for per-prompt positions and demo items."""
    recs = exp1_records()
    pos = ("query_item", "decision", "demo_items")
    df_m, st_m = score_records(tiny, recs, batch_size=3, calibrate=False, positions=pos,
                               demo_state_idx=[0, 3])
    w = io.ActivationWriter(tmp_path / "c", [r["prompt_id"] for r in recs],
                            ["query_item", "decision"], tiny.n_layers + 1, tiny.d_model)
    over = {}
    df_s, st_s = score_records(tiny, recs, batch_size=3, calibrate=False, positions=pos,
                               demo_state_idx=[0, 3], allocate=w.allocate, overflow=over,
                               on_write=w.mark)
    d = st_s["demo_items"]
    w.write_demo_states(d.states, d.index, d.contexts, d.state_indices)
    out = w.close()
    assert over == {}
    np.testing.assert_array_equal(df_m.margin, df_s.margin)
    for p in ("query_item", "decision"):
        acts, _ = io.load_activations(out, p)
        np.testing.assert_array_equal(acts, st_m[p])
    states, index, _, keep = io.load_demo_states(out)
    np.testing.assert_array_equal(states, st_m["demo_items"].states)
    assert keep == [0, 3] and index.equals(st_m["demo_items"].index)


def test_writer_with_demo_items_only(tiny, tmp_path):
    recs = exp1_records()
    w = io.ActivationWriter(tmp_path / "c", [r["prompt_id"] for r in recs], [],
                            tiny.n_layers + 1, tiny.d_model)
    _, st = score_records(tiny, recs, batch_size=4, calibrate=False, positions=("demo_items",),
                          allocate=w.allocate, on_write=w.mark)
    d = st["demo_items"]
    w.write_demo_states(None, d.index, d.contexts, d.state_indices)
    states, _, _, _ = io.load_demo_states(w.close())
    assert states.shape[0] == len(d.index)


def test_streamed_cache_with_a_skipped_batch_is_refused(tiny, tmp_path):
    """Second review: rows count as written per batch, so a forward pass that skipped a batch
    cannot finalize a cache with zero rows in it."""
    recs = exp1_records()
    w = io.ActivationWriter(tmp_path / "c", [r["prompt_id"] for r in recs], ["decision"],
                            tiny.n_layers + 1, tiny.d_model)
    calls = []

    def mark_some(position, rows):
        calls.append(rows)
        if len(calls) > 1:  # pretend later batches were never stored
            return
        w.mark(position, rows)

    score_records(tiny, recs, batch_size=4, calibrate=False, positions=("decision",),
                  allocate=w.allocate, on_write=mark_some)
    with pytest.raises(RuntimeError, match="never written"):
        w.close()


def test_float32_cache_and_overflow_counting(tiny, tmp_path, monkeypatch):
    """cache_dtype float32 stores float32 (no overflow possible); with float16, states beyond
    the float16 range are counted per position (here with a lowered threshold)."""
    from icl_geometry.behavior import scoring

    recs = exp1_records()[:6]
    w = io.ActivationWriter(tmp_path / "c32", [r["prompt_id"] for r in recs], ["decision"],
                            tiny.n_layers + 1, tiny.d_model, dtype="float32")
    over = {}
    score_records(tiny, recs, batch_size=3, calibrate=False, positions=("decision",),
                  allocate=w.allocate, overflow=over, on_write=w.mark)
    acts, _ = io.load_activations(w.close(), "decision")
    assert acts.dtype == np.float32 and over == {}
    monkeypatch.setattr(scoring, "FP16_MAX", 0.0)  # every nonzero value "overflows"
    over16 = {}
    score_records(tiny, recs, batch_size=3, calibrate=False, positions=("decision",),
                  overflow=over16)
    assert over16.get("decision", 0) > 0


def test_cache_reuse_is_refused_on_any_mismatch(tmp_path):
    """Second review 1c and the cache key: format, model revision, dtypes, demo states and
    float16 overflow are all checked before an existing cache is reused."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_behavior", io.REPO_ROOT / "scripts" / "run_behavior.py")
    rb_ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb_)
    w = io.ActivationWriter(tmp_path / "c", ["p0", "p1"], ["decision"], 3, 4)
    w.write([0, 1], "decision", np.zeros((2, 3, 4)))
    expect = {"model": "m", "model_revision": "abc", "dtype": "float32",
              "cache_dtype": "float16"}
    w.write_meta(expect | {"fp16_overflow": {}})
    out = w.close()
    assert rb_.cache_problems(out, ("decision",), None, 3, expect) == []
    bad = rb_.cache_problems(out, ("decision",), None, 3, expect | {"model_revision": "def"})
    assert any("model_revision" in b for b in bad)
    assert any("missing query_item" in b
               for b in rb_.cache_problems(out, ("query_item",), None, 3, expect))
    meta = json.loads((out / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(meta | {"fp16_overflow": {"decision": 2}}))
    assert any("overflow" in b for b in rb_.cache_problems(out, ("decision",), None, 3, expect))
    (out / "meta.json").unlink()  # a pre-format-2 cache
    assert rb_.cache_problems(out, ("decision",), None, 3, expect)


def test_deduplicated_calibration_and_sliced_logits_match_a_direct_pass(tiny):
    """Calibration runs each content-free prompt once and logits only at the last token; both
    must give what a full, per-prompt forward pass gives."""
    from icl_geometry.behavior.scoring import content_free_text, label_token_id

    recs = exp1_records()
    df, _ = score_records(tiny, recs, batch_size=5, calibrate=True)
    tok = tiny.tokenizer
    for i in (0, 1, len(recs) - 1):
        r = recs[i]
        a, c = label_token_id(tok, r["correct_label"]), label_token_id(tok, r["incorrect_label"])
        for text, col in ((r["text"], "margin"), (content_free_text(r), "cf_margin")):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                lp = tiny.model(torch.tensor([ids])).logits[0, -1].log_softmax(-1)
            assert df[col].iloc[i] == pytest.approx(float(lp[a] - lp[c]), abs=1e-4)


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


def test_compare_behavior():
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "compare_behavior", io.REPO_ROOT / "scripts" / "compare_behavior.py")
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    a = pd.DataFrame({"prompt_id": ["p1", "p2", "p3"], "margin": [1.0, -0.5, 0.2],
                      "correct": [True, False, True]})
    b = pd.DataFrame({"prompt_id": ["p2", "p3"], "margin": [-0.5, 0.2005],
                      "correct": [False, True]})
    out = cb.compare(a, b)
    assert out["shared_prompts"] == 2 and out["covers_smaller_run"]
    assert abs(out["columns"]["margin"]["max_abs_diff"] - 5e-4) < 1e-9
    assert out["answer_agreement"] == 1.0 and cb.failures(out, 0.01) == []
    assert cb.failures(out, 1e-4)  # over tolerance
    # review D: NaN must fail (pandas max would skip it), and so must a partial overlap
    b_nan = b.assign(margin=[np.nan, 0.2])
    assert any("non-finite" in f for f in cb.failures(cb.compare(a, b_nan), 0.01))
    # second review 1b: +-inf in the same row of both runs, and a column only one run has
    a_inf, b_inf = a.assign(margin=[1.0, np.inf, 0.2]), b.assign(margin=[np.inf, 0.2])
    assert any("non-finite" in f for f in cb.failures(cb.compare(a_inf, b_inf), 0.01))
    assert any("only one run" in f
               for f in cb.failures(cb.compare(a.assign(cf_margin=0.1), b), 0.01))
    b_short = pd.DataFrame({"prompt_id": ["p2", "p9"], "margin": [-0.5, 0.1],
                            "correct": [False, True]})
    assert any("shared" in f for f in cb.failures(cb.compare(a, b_short), 0.01))
    # the calibration columns are compared too
    a2 = a.assign(cf_margin=[0.1, 0.2, 0.3], label_mass=0.9)
    b2 = b.assign(cf_margin=[0.2, 0.9], label_mass=0.9)
    assert any("cf_margin" in f for f in cb.failures(cb.compare(a2, b2), 0.01))
