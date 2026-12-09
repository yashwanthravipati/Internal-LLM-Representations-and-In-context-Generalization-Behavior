"""Component ablation at the answer position (D-040).

A component is one attention head (a full-attention head or a Gated DeltaNet linear-attention
head, Qwen3.5's two token mixers) or one block's MLP. Ablating it replaces what it writes into
the residual stream at one token per prompt (the final, answer token) with a reference value,
and leaves every other token and component as it was:

* a head's write is its slice of the input to the mixer's output projection (`o_proj` for full
  attention, after the sigmoid output gate; `out_proj` for linear attention, after the gated
  per-head RMSNorm), so replacing that slice replaces exactly the head's contribution
  W_O[:, slice] x[slice];
* an MLP's write is its output.

With the reference value set to the component's mean over reference prompts (per label set, in
the scripts), this is mean ablation: the component's prompt-specific information at the answer
token is removed and its typical contribution kept. Later components see the ablated residual,
so compensation by them ("self-repair") is part of the measured effect.

Values are captured and replaced in the model's dtype (float32 in this project, D-017), so
replacing a component's slice with its own captured value reproduces the unablated run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from icl_geometry.models.loading import LoadedModel
from icl_geometry.models.patching import _batches, _pad

KINDS = ("attn", "linear", "mlp")


@dataclass(frozen=True, order=True)
class Component:
    layer: int  # block index, 0 .. n_layers - 1 (block l writes state l + 1)
    kind: str  # "attn" (full attention head), "linear" (linear-attention head) or "mlp"
    head: int = -1  # head index; -1 for an MLP

    @property
    def name(self) -> str:
        if self.kind == "mlp":
            return f"L{self.layer}.mlp"
        return f"L{self.layer}.{self.kind}{self.head}"

    @classmethod
    def parse(cls, name: str) -> Component:
        layer, rest = name.split(".")
        if rest == "mlp":
            return cls(int(layer[1:]), "mlp")
        for kind in ("attn", "linear"):
            if rest.startswith(kind):
                return cls(int(layer[1:]), kind, int(rest[len(kind):]))
        raise ValueError(f"not a component name: {name}")


def components(lm: LoadedModel) -> list[Component]:
    """Every head and MLP of the model, in block order (heads before the block's MLP)."""
    out = []
    for i, blk in enumerate(lm.blocks):
        if hasattr(blk, "linear_attn"):
            out += [Component(i, "linear", h) for h in range(blk.linear_attn.num_v_heads)]
        elif hasattr(blk, "self_attn"):
            n = lm.text_config.num_attention_heads
            out += [Component(i, "attn", h) for h in range(n)]
        out.append(Component(i, "mlp"))
    return out


def site(lm: LoadedModel, c: Component) -> tuple[torch.nn.Module, str, slice]:
    """(module, "in" or "out", slice): where the component's write is read and replaced. "in":
    the input of an output projection (a forward pre-hook); "out": a module's output."""
    blk = lm.blocks[c.layer]
    if c.kind == "mlp":
        return blk.mlp, "out", slice(None)
    if c.kind == "attn":
        d = blk.self_attn.head_dim
        return blk.self_attn.o_proj, "in", slice(c.head * d, (c.head + 1) * d)
    if c.kind == "linear":
        d = blk.linear_attn.head_v_dim
        return blk.linear_attn.out_proj, "in", slice(c.head * d, (c.head + 1) * d)
    raise ValueError(c.kind)


def write_matrix(lm: LoadedModel, c: Component) -> np.ndarray | None:
    """[d_model, dim]: maps the component's slice to its residual write (None for an MLP, whose
    output already is the write)."""
    mod, where, sl = site(lm, c)
    if where == "out":
        return None
    return mod.weight[:, sl].detach().float().cpu().numpy()


def _group(lm: LoadedModel, comps) -> dict[int, tuple[torch.nn.Module, str, list]]:
    """Components grouped by the module whose input or output they live in."""
    by: dict[int, tuple[torch.nn.Module, str, list]] = {}
    for c in comps:
        mod, where, sl = site(lm, c)
        by.setdefault(id(mod), (mod, where, []))[2].append((c, sl))
    return by


@torch.no_grad()
def capture_components(lm: LoadedModel, seqs: list[list[int]], tokens: list[int], comps,
                       batch_size: int = 16) -> dict[Component, np.ndarray]:
    """Per component, [N, dim]: its value at token `tokens[i]` of sequence i (unablated)."""
    comps = list(comps)
    groups = _group(lm, comps)
    out: dict[Component, np.ndarray] = {}
    for b in _batches(seqs, batch_size):
        ids, mask, _ = _pad(lm, seqs, b)
        rows = torch.arange(len(b))
        tok = torch.tensor([tokens[i] for i in b])
        got: dict[int, torch.Tensor] = {}
        handles = []

        def rec(key, where, got=got, rows=rows, tok=tok):
            def pre(module, args):
                got[key] = args[0][rows.to(args[0].device), tok.to(args[0].device)].float().cpu()

            def post(module, args, output):
                h = output if torch.is_tensor(output) else output[0]
                got[key] = h[rows.to(h.device), tok.to(h.device)].float().cpu()
            return pre if where == "in" else post

        for key, (mod, where, _) in groups.items():
            handles.append(mod.register_forward_pre_hook(rec(key, where)) if where == "in"
                           else mod.register_forward_hook(rec(key, where)))
        try:
            lm.model(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        for key, (_, _, items) in groups.items():
            for c, sl in items:
                v = got[key][:, sl].numpy()
                if c not in out:
                    out[c] = np.zeros((len(seqs), v.shape[1]), dtype=np.float32)
                out[c][b] = v
    return out


@torch.no_grad()
def ablated_label_logps(lm: LoadedModel, seqs: list[list[int]],
                        label_ids: list[tuple[int, int]], tokens: list[int],
                        values: dict[Component, np.ndarray], batch_size: int = 16) -> np.ndarray:
    """[N, 2] log-probabilities of (label_ids[i][0], label_ids[i][1]) at the final position of
    sequence i, with every component in `values` set to values[c][i] ([N, dim]) at token
    `tokens[i]`. An empty `values` runs the prompts unablated."""
    groups = _group(lm, values)
    n = len(seqs)
    for c, v in values.items():
        if v.shape[0] != n:
            raise ValueError(f"{c.name}: {v.shape[0]} values for {n} sequences")
    out = np.zeros((n, 2))
    for b in _batches(seqs, batch_size):
        ids, mask, last = _pad(lm, seqs, b)
        rows = torch.arange(len(b))
        tok = torch.tensor([tokens[i] for i in b])
        handles = []

        def setter(items, where, b=b, rows=rows, tok=tok):
            vals = [(sl, torch.from_numpy(np.ascontiguousarray(values[c][b]))) for c, sl in items]

            def apply(x):
                x = x.clone()
                r, t = rows.to(x.device), tok.to(x.device)
                for sl, v in vals:
                    x[r, t, sl] = v.to(x.device, x.dtype)
                return x

            def pre(module, args):
                return (apply(args[0]), *args[1:])

            def post(module, args, output):
                if torch.is_tensor(output):
                    return apply(output)
                return (apply(output[0]), *output[1:])
            return pre if where == "in" else post

        for _, (mod, where, items) in groups.items():
            handles.append(mod.register_forward_pre_hook(setter(items, where)) if where == "in"
                           else mod.register_forward_hook(setter(items, where)))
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


def label_set_means(values: np.ndarray, label_sets: np.ndarray, ref: np.ndarray) -> dict:
    """Per label set, the mean of values[ref & (label_sets == ls)] ([dim])."""
    out = {}
    for ls in np.unique(label_sets):
        m = ref & (label_sets == ls)
        if not m.any():
            raise ValueError(f"no reference prompts for label set {ls}")
        out[ls] = values[m].mean(0)
    return out


def write_size(lm: LoadedModel, c: Component, values: np.ndarray, means: dict,
               label_sets: np.ndarray) -> float:
    """RMS over prompts of the norm of the change mean ablation makes to the residual write:
    ||W (x_i - mean_ls(i))|| (W = identity for an MLP). Used to match random controls."""
    dev = values - np.stack([means[ls] for ls in label_sets])
    W = write_matrix(lm, c)
    w = dev if W is None else dev @ W.T
    return float(np.sqrt((w ** 2).sum(1).mean()))
