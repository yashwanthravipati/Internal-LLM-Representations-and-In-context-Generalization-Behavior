"""Activation patching (T-044) on the tiny model, with exact known answers."""

import numpy as np
import pytest

from icl_geometry.models.patching import Patch, capture_states, patched_label_logps


@pytest.fixture(scope="module")
def seqs(tiny):
    texts = ["dog -> foo\noak -> bar\ncat ->", "sparrow -> foo\nfern -> bar\nwren -> foo\nelm ->",
             "hammer -> bar\nrose -> foo\ntulip ->"]
    ids = [tiny.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    lab = (tiny.tokenizer.encode(" foo")[0], tiny.tokenizer.encode(" bar")[0])
    return ids, [lab] * len(ids)


def test_self_patch_changes_nothing(tiny, seqs):
    ids, labs = seqs
    last = [len(s) - 1 for s in ids]
    own = capture_states(tiny, ids, last)
    base = patched_label_logps(tiny, ids, labs, [[] for _ in ids], batch_size=2)
    patches = [[Patch(last[i], s, own[i, s]) for s in (1, 2, 3)] for i in range(len(ids))]
    np.testing.assert_allclose(patched_label_logps(tiny, ids, labs, patches, batch_size=2), base,
                               atol=1e-5)


def test_patching_the_last_state_at_the_final_token_transplants_the_answer(tiny, seqs):
    ids, labs = seqs
    last = [len(s) - 1 for s in ids]
    src = capture_states(tiny, ids, last)
    L = tiny.n_layers
    base = patched_label_logps(tiny, ids, labs, [[] for _ in ids])
    # target 0 gets source 1's final-token state at the last block: its readout becomes source 1's
    out = patched_label_logps(tiny, ids[:1], labs[:1], [[Patch(last[0], L, src[1, L])]])
    np.testing.assert_allclose(out[0], base[1], atol=1e-4)


def test_patching_an_earlier_token_changes_the_readout(tiny, seqs):
    ids, labs = seqs
    base = patched_label_logps(tiny, ids, labs, [[] for _ in ids])
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(tiny.d_model).astype(np.float32) * 5
    # an earlier token: the final readout changes
    early = patched_label_logps(tiny, ids[:1], labs[:1], [[Patch(1, 1, noise)]])
    assert not np.allclose(early[0], base[0], atol=1e-4)
    with pytest.raises(ValueError):
        patched_label_logps(tiny, ids[:1], labs[:1], [[Patch(1, 0, noise)]])


def test_batching_does_not_change_patched_results(tiny, seqs):
    ids, labs = seqs
    last = [len(s) - 1 for s in ids]
    src = capture_states(tiny, ids, last)
    patches = [[Patch(last[i], 2, src[(i + 1) % 3, 2])] for i in range(3)]
    one = np.concatenate([patched_label_logps(tiny, [ids[i]], [labs[i]], [patches[i]])
                          for i in range(3)])
    np.testing.assert_allclose(patched_label_logps(tiny, ids, labs, patches, batch_size=3), one,
                               atol=1e-5)
