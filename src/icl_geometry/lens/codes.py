"""What the model is poised to verbalize about each item: J-lens codes of neutral item states
(method A, D-024; T-047).

For an item's neutral state h at lens layer l:

* `recon`: its J-space component, the sparse non-negative combination of <= k concept vectors
  v_t = J_l^T (g * W_U[t]) found by gradient pursuit (lens/jspace.py), in residual space;
* `scores`: lens logits of a fixed concept vocabulary (norm(J_l h) . W_U[t]), centred per item
  across the vocabulary: the item's profile over words it could be described with.

With the logit lens (J = I) the same functions give the control codes.
"""

from __future__ import annotations

import numpy as np
import torch

from icl_geometry.lens.jlens_wrapper import Lens
from icl_geometry.lens.jspace import build_dictionary, gradient_pursuit
from icl_geometry.models.loading import LoadedModel


@torch.no_grad()
def lens_scores(lm: LoadedModel, lens: Lens, H: torch.Tensor, layer: int,
                token_ids: list[int], batch: int = 512) -> np.ndarray:
    """[N, len(token_ids)] lens logits of `token_ids` for residuals H [N, d] at lens layer."""
    W = lm.model.lm_head.weight[token_ids].float()
    out = []
    for s in range(0, len(H), batch):
        z = lens.transport(H[s : s + batch].to(W.device), layer)
        out.append((lm.model.model.norm(z.to(W.dtype)).float() @ W.T).cpu().numpy())
    return np.concatenate(out)


def item_codes(lm: LoadedModel, lens: Lens, H: torch.Tensor, layer: int, vocab: list[int],
               concepts: list[int], k: int = 25) -> dict[str, np.ndarray]:
    """recon [N, d], atoms [N, k] (token ids, -1 unused), coefs [N, k], scores [N, C]
    (centred per item), variance_explained (scalar array)."""
    from icl_geometry.lens.jspace import variance_explained

    dic = build_dictionary(lm, lens, layer, vocab)
    code = gradient_pursuit(H.float(), dic.atoms, k)
    scores = lens_scores(lm, lens, H, layer, concepts)
    return {"recon": code.recon.numpy(), "atoms": code.token_ids(dic),
            "coefs": code.coefs.numpy(),
            "scores": scores - scores.mean(1, keepdims=True),
            "variance_explained": np.array(variance_explained(H.float(), code.recon))}
