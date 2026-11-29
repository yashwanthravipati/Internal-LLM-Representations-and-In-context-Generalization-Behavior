"""Batched label scoring and residual-stream caching (T-015, T-020).

One forward pass per prompt gives both behavior (log-probabilities of the two candidate labels
at the decision position) and, optionally, residual states at the `query_item` (last subtoken
of the query item) and `decision` (final prompt token) positions, in the convention of
`icl_geometry.models.loading` (states[0] = embeddings, states[l + 1] = block l output).

Padding: right padding, with per-row indexing of the last real token. With a causal model the
pad tokens cannot affect earlier positions (tested in tests/test_scoring.py).

Contextual calibration (Zhao et al. 2021): the same demos with the content-free query "N/A";
its label log-odds are subtracted from the prompt's margin.

`demo_items` (T-027): states at the last subtoken of every demo item. Under a causal model
they depend only on the tokens up to that item, so prompts that share the demo prefix (same
demos, labels, order and header; about 2 to 6 queries per prefix in our prompt sets) share
them exactly. They are stored once per *demo context* (`DemoStates`), optionally for a subset
of states to bound memory on large models.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from icl_geometry.models.loading import LoadedModel, ResidualRecorder
from icl_geometry.tasks.templates import TEMPLATES
from icl_geometry.tasks.tokenization import last_token_indices, span_token_indices

CONTENT_FREE = "N/A"
FP16_MAX = 65504.0

# allocate(position, shape) -> float16 array the states are written into (e.g. a memmap)
Allocator = Callable[[str, tuple[int, ...]], np.ndarray]


def _zeros(position: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=np.float16)


def _keeps_logits(model) -> bool:
    """Whether the model's forward accepts `logits_to_keep` (recent transformers)."""
    return "logits_to_keep" in inspect.signature(model.forward).parameters


@dataclass
class DemoStates:
    """`states[row]` is the state of demo `index.k[row]` (prompt order) of context
    `index.context[row]`; `contexts` maps every prompt to its context."""

    states: np.ndarray  # [n_rows, len(state_indices), d_model] float16
    index: pd.DataFrame  # row, context, k, pos (token index in the prompt), item, label
    contexts: pd.DataFrame  # prompt_id, context
    state_indices: list[int]


def record_header(rec: dict) -> str | None:
    """The explicit-rule preamble, if any (everything before the first blank line)."""
    if rec.get("condition") == "explicit_rule":
        return rec["text"][: rec["text"].index("\n\n") + 2]
    return None


def demo_spans(rec: dict) -> list[tuple[int, int]]:
    """Char spans of the demo items in `rec["text"]`, by re-rendering the record."""
    text, _, spans = TEMPLATES[rec["template_id"]].render_spans(
        [(d["item"], d["label"]) for d in rec["demos"]], rec["query_item"], record_header(rec))
    if text != rec["text"]:
        raise ValueError(f"re-rendered text differs for {rec.get('prompt_id')}")
    return spans


def demo_contexts(tok, records: list[dict]) -> tuple[list[list[int] | None], list[int], dict]:
    """Per record: demo token indices (None if its context was seen earlier, or it has no
    demos), its context id (-1 without demos) and the first record of each context.

    A context is the token prefix up to the last demo item plus the demo labels: the states do
    not depend on the last label, but the stored index lists labels, so prompts whose demos
    differ only in the last label get separate contexts."""
    idx, ctx, first, seen = [], [], {}, {}
    for i, r in enumerate(records):
        if not r["demos"]:
            idx.append(None)
            ctx.append(-1)
            continue
        ids, d = last_token_indices(tok, r["text"], demo_spans(r))
        key = (tuple(ids[: max(d) + 1]), tuple(x["label"] for x in r["demos"]))
        if key in seen:
            idx.append(None)
            ctx.append(seen[key])
        else:
            seen[key] = len(seen)
            first[seen[key]] = i
            idx.append(d)
            ctx.append(seen[key])
    return idx, ctx, first


def label_token_id(tok, label: str) -> int:
    ids = tok.encode(label, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"label {label!r} is not a single token: {ids}")
    return ids[0]


def encode_record(tok, text: str, span: tuple[int, int] | None) -> tuple[list[int], int | None]:
    """Token ids and the index of the query item's last subtoken (None without a span)."""
    if span is None:
        return tok(text, add_special_tokens=False)["input_ids"], None
    inside, ids, _ = span_token_indices(tok, text, tuple(span))
    return ids, inside[-1]


def content_free_text(rec: dict) -> str:
    template = TEMPLATES[rec["template_id"]]
    text, _ = template.render([(d["item"], d["label"]) for d in rec["demos"]], CONTENT_FREE,
                              header=record_header(rec))
    return text


def _batches(order: list[int], batch_size: int) -> Iterator[list[int]]:
    for i in range(0, len(order), batch_size):
        yield order[i : i + batch_size]


@torch.no_grad()
def run_forward(
    lm: LoadedModel,
    seqs: list[list[int]],
    query_idx: list[int | None],
    batch_size: int = 16,
    label_ids: list[tuple[int, int]] | None = None,
    positions: tuple[str, ...] = (),
    progress: bool = False,
    demo_idx: list[list[int] | None] | None = None,
    demo_rows: list[int | None] | None = None,
    demo_state_idx: list[int] | None = None,
    allocate: Allocator | None = None,
    overflow: dict[str, int] | None = None,
    on_write: Callable[[str, list[int]], None] | None = None,
):
    """Runs all sequences (sorted by length for efficient batching).

    Returns (label_logps [N, 2] or None, label_mass [N] or None,
             states {position: float16 array [N, n_layers + 1, d_model]}). With "demo_items" in
    `positions`, states["demo_items"] is [n_demo_rows, len(demo_state_idx), d_model]: the
    demo tokens `demo_idx[i]` of sequence i go to rows demo_rows[i], demo_rows[i] + 1, ...
    (sequences with demo_idx[i] None contribute nothing).

    `allocate` creates the state arrays (default: zeros in memory); pass one that returns
    memmaps to stream states to disk batch by batch; `on_write(position, rows)` is called after
    each batch is stored (rows of the array: prompts, or demo rows for "demo_items"). States
    are cast to each array's dtype. Logits are computed only at the positions scored
    (`logits_to_keep`), which gives the same values with less work. States outside the float16
    range are counted per position in `overflow` when stored as float16 (they become +-inf);
    a non-finite float32 state raises.
    """
    n = len(seqs)
    order = sorted(range(n), key=lambda i: len(seqs[i]))
    pad = lm.tokenizer.pad_token_id
    allocate = allocate or _zeros
    overflow = {} if overflow is None else overflow
    logps = np.zeros((n, 2), dtype=np.float64) if label_ids else None
    mass = np.zeros(n, dtype=np.float64) if label_ids else None
    states = {p: allocate(p, (n, lm.n_layers + 1, lm.d_model))
              for p in positions if p != "demo_items"}
    keep = list(range(lm.n_layers + 1)) if demo_state_idx is None else list(demo_state_idx)
    if "demo_items" in positions:
        n_demo = sum(len(d) for d in demo_idx if d is not None)
        states["demo_items"] = allocate("demo_items", (n_demo, len(keep), lm.d_model))
    slice_logits = _keeps_logits(lm.model)
    batches = list(_batches(order, batch_size))
    for b in tqdm(batches, disable=not progress, desc="forward"):
        lens = [len(seqs[i]) for i in b]
        width = max(lens)
        ids = torch.full((len(b), width), pad, dtype=torch.long)
        mask = torch.zeros((len(b), width), dtype=torch.long)
        for r, i in enumerate(b):
            ids[r, : lens[r]] = torch.tensor(seqs[i])
            mask[r, : lens[r]] = 1
        rows = torch.arange(len(b))
        last = torch.tensor(lens) - 1
        kw, col = {}, last
        if slice_logits:  # logits only at each row's last token (batches are length-sorted)
            keep_pos = torch.unique(last)
            kw["logits_to_keep"] = keep_pos.to(lm.device)
            col = torch.searchsorted(keep_pos, last)
        with ResidualRecorder(lm.blocks) as rec:
            out = lm.model(input_ids=ids.to(lm.device), attention_mask=mask.to(lm.device),
                           output_hidden_states=bool(positions), use_cache=False, **kw)
        if label_ids is not None:
            lp = out.logits[rows, col].float().log_softmax(-1).cpu()
            for r, i in enumerate(b):
                a, c = label_ids[i]
                logps[i] = (lp[r, a].item(), lp[r, c].item())
                mass[i] = float(lp[r, a].exp() + lp[r, c].exp())
        for p in positions:
            if p == "demo_items":
                rr, tt, dst = [], [], []
                for r, i in enumerate(b):
                    if demo_idx[i] is not None:
                        rr += [r] * len(demo_idx[i])
                        tt += demo_idx[i]
                        dst += range(demo_rows[i], demo_rows[i] + len(demo_idx[i]))
                if not rr:
                    continue
                rows_p, idx = torch.tensor(rr), torch.tensor(tt)
                sel = keep
            elif p == "decision":
                rows_p, idx, sel = rows, last, None
            elif p == "query_item":
                rows_p, idx, sel = rows, torch.tensor([query_idx[i] for i in b]), None
            else:
                raise ValueError(p)
            layer_states = [out.hidden_states[0][rows_p, idx]] + [
                rec.outputs[j][rows_p, idx] for j in range(lm.n_layers)]
            if sel is not None:
                layer_states = [layer_states[s] for s in sel]
            st = torch.stack(layer_states, dim=1).float()
            if not torch.isfinite(st).all():
                raise FloatingPointError(f"non-finite {p} states in a batch")
            out_rows = dst if p == "demo_items" else b
            if states[p].dtype == np.float16:
                n_over = int((st.abs() > FP16_MAX).sum())
                if n_over:
                    overflow[p] = overflow.get(p, 0) + n_over
            states[p][out_rows] = st.cpu().numpy().astype(states[p].dtype)
            if on_write is not None:
                on_write(p, list(out_rows))
    return logps, mass, states


def score_records(
    lm: LoadedModel,
    records: list[dict],
    batch_size: int = 16,
    calibrate: bool = True,
    positions: tuple[str, ...] = (),
    progress: bool = False,
    demo_state_idx: list[int] | None = None,
    allocate: Allocator | None = None,
    overflow: dict[str, int] | None = None,
    on_write: Callable[[str, list[int]], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Behavior table (one row per record) and optional cached states per position
    (`DemoStates` for "demo_items", saving only `demo_state_idx` if given). `allocate`,
    `overflow` and `on_write` as in `run_forward`.

    Contextual calibration runs each distinct content-free prompt once: the queries of one demo
    context share it (their label pairs differ only in order)."""
    tok = lm.tokenizer
    seqs, qidx, labs = [], [], []
    for r in records:
        ids, qi = encode_record(tok, r["text"], r.get("query_span"))
        seqs.append(ids)
        qidx.append(qi)
        labs.append((label_token_id(tok, r["correct_label"]),
                     label_token_id(tok, r["incorrect_label"])))
    didx = drows = None
    if "demo_items" in positions:
        didx, ctx, first = demo_contexts(tok, records)
        drows, nxt = [], 0
        for d in didx:
            drows.append(None if d is None else nxt)
            nxt += 0 if d is None else len(d)
    logps, mass, states = run_forward(lm, seqs, qidx, batch_size, labs, positions, progress,
                                      didx, drows, demo_state_idx, allocate, overflow, on_write)
    if "demo_items" in positions:
        index = pd.DataFrame(
            [{"row": drows[i] + k, "context": c, "k": k, "pos": didx[i][k],
              "item": records[i]["demos"][k]["item"], "label": records[i]["demos"][k]["label"]}
             for c, i in first.items() for k in range(len(didx[i]))],
            columns=["row", "context", "k", "pos", "item", "label"]).sort_values("row")
        states["demo_items"] = DemoStates(
            states["demo_items"], index.reset_index(drop=True),
            pd.DataFrame({"prompt_id": [r["prompt_id"] for r in records], "context": ctx}),
            list(range(lm.n_layers + 1)) if demo_state_idx is None else list(demo_state_idx))
    df = pd.DataFrame({
        "prompt_id": [r["prompt_id"] for r in records],
        "model": lm.model_id,
        "logp_correct": logps[:, 0],
        "logp_incorrect": logps[:, 1],
        "label_mass": mass,
    })
    df["margin"] = df.logp_correct - df.logp_incorrect
    df["correct"] = df.margin > 0
    if calibrate:
        uniq: dict[tuple, int] = {}
        u_seqs, u_labs, back = [], [], []
        for r, (a, c) in zip(records, labs, strict=True):
            ids = encode_record(tok, content_free_text(r), None)[0]
            key = (tuple(ids), min(a, c), max(a, c))
            if key not in uniq:
                uniq[key] = len(u_seqs)
                u_seqs.append(ids)
                u_labs.append((min(a, c), max(a, c)))
            back.append((uniq[key], a > c))
        u_logps, u_mass, _ = run_forward(lm, u_seqs, [None] * len(u_seqs), batch_size, u_labs,
                                         (), progress)
        j = np.array([k for k, _ in back], dtype=int)
        swap = np.array([sw for _, sw in back], dtype=bool)
        cf_logps = u_logps[j]
        cf_logps[swap] = cf_logps[swap][:, ::-1]
        cf_mass = u_mass[j]
        df["cf_margin"] = cf_logps[:, 0] - cf_logps[:, 1]
        df["cf_label_mass"] = cf_mass
        df["margin_calibrated"] = df.margin - df.cf_margin
        df["correct_calibrated"] = df.margin_calibrated > 0
    return df, states
