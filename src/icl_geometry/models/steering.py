"""Mean ablation along a direction at one (token, state) per prompt (D-031).

The target prompt is run with the residual state at `state` (the output of block state - 1,
as in models/patching.py) at its token `tokens[i]` replaced by
h - scale * ((h . u_i) - mean_proj_i) u_i, and the two labels' log-probabilities are read at the
final position. The direction and mean projection may be shared ([d], scalar) or given per
prompt ([N, d], [N]): the order direction differs between label sets, so each prompt is ablated
along its own label set's direction. scale = 0 runs the prompt unchanged; scale = 1 removes the
variation along u_i.
"""

from __future__ import annotations

import numpy as np
import torch

from icl_geometry.models.loading import LoadedModel
from icl_geometry.models.patching import _batches, _pad


@torch.no_grad()
def ablated_label_logps(lm: LoadedModel, seqs: list[list[int]],
                        label_ids: list[tuple[int, int]], tokens: list[int], state: int,
                        direction: np.ndarray, mean_proj: float | np.ndarray,
                        scale: float = 1.0, batch_size: int = 16) -> np.ndarray:
    """[N, 2] log-probabilities of (label_ids[i][0], label_ids[i][1]) at the final position of
    sequence i with the mean ablation applied at (tokens[i], state). `direction` is [d] or
    [N, d] (unit rows); `mean_proj` a scalar or [N]."""
    if not 1 <= state <= lm.n_layers:
        raise ValueError(f"state {state} cannot be ablated")
    n = len(seqs)
    U = np.asarray(direction, dtype=np.float32)
    U = np.broadcast_to(U, (n, U.shape[-1])) if U.ndim == 1 else U
    mp = np.broadcast_to(np.asarray(mean_proj, dtype=np.float32), (n,))
    if U.shape[0] != n:
        raise ValueError(f"{U.shape[0]} directions for {n} sequences")
    out = np.zeros((n, 2))
    for b in _batches(seqs, batch_size):
        ids, mask, last = _pad(lm, seqs, b)
        rows = torch.arange(len(b))
        toks = torch.tensor([tokens[i] for i in b])
        ub = torch.from_numpy(np.ascontiguousarray(U[b]))
        mb = torch.from_numpy(np.ascontiguousarray(mp[b]))

        def fn(module, inputs, output, rows=rows, toks=toks, ub=ub, mb=mb):
            h = output if torch.is_tensor(output) else output[0]
            uu = ub.to(h.device, torch.float32)
            v = h[rows.to(h.device), toks.to(h.device)].float()
            proj = (v * uu).sum(-1) - mb.to(h.device)
            v = v - scale * proj[:, None] * uu
            h[rows.to(h.device), toks.to(h.device)] = v.to(h.dtype)

        handle = lm.blocks[state - 1].register_forward_hook(fn)
        try:
            logits = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        finally:
            handle.remove()
        lp = logits[torch.arange(len(b)), last.to(logits.device)].float().log_softmax(-1).cpu()
        for r, i in enumerate(b):
            a, c = label_ids[i]
            out[i] = (lp[r, a].item(), lp[r, c].item())
    return out
