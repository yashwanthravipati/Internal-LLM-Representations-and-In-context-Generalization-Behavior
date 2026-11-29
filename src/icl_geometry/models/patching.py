"""Activation patching (interchange interventions) for causal tests (T-044, D-026).

A target prompt is run with the residual state at chosen (token, state) pairs replaced by
vectors taken from a source prompt, and the two labels' log-probabilities are read at the
final position. States follow the usual convention: state s is the output of block s - 1
(s = 1 .. n_layers); state 0, the embeddings, is not patched. Each block's later computation
sees the patched value, so patching state s at a token changes that token from layer s on and,
through attention, every later token.

Source vectors are captured in float32 (`capture_states`), not from the float16 caches, so a
prompt patched with its own states is reproduced exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from icl_geometry.models.loading import LoadedModel, ResidualRecorder


@dataclass(frozen=True)
class Patch:
    token: int  # token index in the target sequence
    state: int  # state index, 1 .. n_layers
    vector: np.ndarray  # [d_model]


def _batches(seqs: list[list[int]], batch_size: int):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for s in range(0, len(order), batch_size):
        yield order[s : s + batch_size]


def _pad(lm: LoadedModel, seqs: list[list[int]], b: list[int]):
    lens = [len(seqs[i]) for i in b]
    ids = torch.full((len(b), max(lens)), lm.tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for r, i in enumerate(b):
        ids[r, : lens[r]] = torch.tensor(seqs[i])
        mask[r, : lens[r]] = 1
    return ids.to(lm.device), mask.to(lm.device), torch.tensor(lens) - 1


@torch.no_grad()
def capture_states(lm: LoadedModel, seqs: list[list[int]], tokens: list[int],
                   batch_size: int = 16) -> np.ndarray:
    """float32 [N, n_layers + 1, d_model]: every state at token `tokens[i]` of sequence i."""
    out = np.zeros((len(seqs), lm.n_layers + 1, lm.d_model), dtype=np.float32)
    for b in _batches(seqs, batch_size):
        ids, mask, _ = _pad(lm, seqs, b)
        rows = torch.arange(len(b))
        tok = torch.tensor([tokens[i] for i in b])
        with ResidualRecorder(lm.blocks) as rec:
            hs = lm.model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                          use_cache=False).hidden_states
        st = [hs[0][rows, tok]] + [rec.outputs[j][rows, tok] for j in range(lm.n_layers)]
        out[b] = torch.stack(st, 1).float().cpu().numpy()
    return out


@torch.no_grad()
def patched_label_logps(lm: LoadedModel, seqs: list[list[int]],
                        label_ids: list[tuple[int, int]], patches: list[list[Patch]],
                        batch_size: int = 16) -> np.ndarray:
    """[N, 2] log-probabilities of (label_ids[i][0], label_ids[i][1]) at the final position of
    sequence i, run with `patches[i]` applied (an empty list runs it unpatched)."""
    out = np.zeros((len(seqs), 2))
    for b in _batches(seqs, batch_size):
        ids, mask, last = _pad(lm, seqs, b)
        by_block: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        for r, i in enumerate(b):
            for p in patches[i]:
                if not 1 <= p.state <= lm.n_layers:
                    raise ValueError(f"state {p.state} cannot be patched")
                by_block.setdefault(p.state - 1, []).append((r, p.token, p.vector))
        handles = []

        def hook(entries):
            rows = torch.tensor([e[0] for e in entries])
            toks = torch.tensor([e[1] for e in entries])
            vecs = torch.from_numpy(np.stack([e[2] for e in entries]))

            def fn(module, inputs, output):
                h = output if torch.is_tensor(output) else output[0]
                h[rows.to(h.device), toks.to(h.device)] = vecs.to(h.device, h.dtype)
            return fn

        for j, entries in by_block.items():
            handles.append(lm.blocks[j].register_forward_hook(hook(entries)))
        try:
            logits = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        finally:
            for h in handles:
                h.remove()
        lp = logits[torch.arange(len(b)), last.to(logits.device)].float().log_softmax(-1).cpu()
        for r, i in enumerate(b):
            a, c = label_ids[i]
            out[i] = (lp[r, a].item(), lp[r, c].item())
    return out
