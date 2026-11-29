# Compute environment

_Measured 2026-10-26 (T-003) with `scripts/smoke_test.py`._

## Hardware

| | |
|---|---|
| Machine | MacBook Pro, Apple M5 Pro, 24 GB unified memory, arm64 |
| OS | macOS 26 (Darwin 25.6) |
| GPU | Apple GPU via PyTorch MPS. **Not available inside the Claude Code sandbox** (torch reports "MPS backend is supported on macOS 14.0+", a sandbox artefact). Agent runs therefore use the CPU; runs launched by the user outside the sandbox can use `device: mps`. No CUDA. |
| Disk | ~340 GB free |
| Software | Python 3.12.15 (uv venv), torch 2.14.1, transformers 5.20.2, jlens @ 581d398 |
| Course compute | Unknown until T-001 (the plan assumes one 16 GB GPU) |
| Remote GPU | **Modal** (D-017, T-008): model stages run there, not on this laptop. See below and RUNBOOK §0b. |

## Models (CPU, float32, 5 threads)

| Model | Params | n_layers | d_model | Arch | Peak RSS | Throughput (~100-token prompts) | 4-shot toy prompt: p(correct), label mass |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-0.8B (post-trained) | 752 M | 24 | 1024 | hybrid: 3 Gated-DeltaNet (linear attention) : 1 full attention | 7.9 GB | ~4 prompts/s (bs 16) | 0.33 (" foo"), 0.62 |
| Qwen/Qwen3.5-2B-Base | 1.88 B | 24 | 2048 | same hybrid | 13.1 GB | ~2.3 prompts/s (bs 16–32) | 0.69 (" foo"), 0.88 |

The Qwen3.5 checkpoints load through `AutoModelForCausalLM` as the text-only `Qwen3_5ForCausalLM` (`model.model.layers`, `model.model.norm`, `model.lm_head`), so `jlens.from_hf` finds them with the default layout.

**Important speed fix.** Without the `causal_conv1d` package, transformers' Qwen3.5 Gated DeltaNet uses a depthwise `F.conv1d` that PyTorch runs on the CPU as ~100k tiny conv2d calls per forward pass (~80% of runtime). `icl_geometry.models.fast_kernels` replaces it with an exact shifted-sum implementation (max state difference 1.6e-5 in fp32), which made forward passes **~15× faster** (32 prompts × 48 tokens: 40 s → 2.6 s). `load_model` applies the patch automatically. The `chunk_gated_delta_rule` reference implementation is still used (no flash-linear-attention on CPU); it is not the bottleneck.

### Checks (both models)

- `hidden_states` has n_layers + 1 = 25 entries. Entries 1..23 equal the block outputs; **the last entry has the final norm applied** (it equals `norm(block 23 output)`, not the block output). Our extraction therefore uses forward hooks on the blocks, matching `jlens` exactly (max difference 0.0).
- `unembed(final block output)` reproduces the model's logits.
- Right padding leaves real-token states unchanged (max |Δ| ≈ 1e-5), including through the linear-attention blocks. We pad on the right and index positions per row.

## Storage estimate (PLAN §7.4)

bytes ≈ n_prompts × n_positions × (n_layers + 1) × d_model × 2 (fp16)

| Model | per prompt (2 positions, 25 states) | 10k prompts | 15k prompts |
|---|---|---|---|
| Qwen3.5-0.8B (d = 1024) | 102 KB | 1.0 GB | 1.5 GB |
| Qwen3.5-2B-Base (d = 2048) | 205 KB | 2.0 GB | 3.1 GB |

## Wall-clock estimates (CPU, agent sandbox)

Prompts in this project are short (roughly 20–80 tokens), so these are conservative.

| Sweep | 0.8B | 2B-Base |
|---|---|---|
| 15k prompts, forward pass + activation caching | ~1 h | ~2 h |

Using MPS outside the sandbox should be several times faster; measure with `uv run python scripts/smoke_test.py --model <id> --device mps --dtype bfloat16`.

## Remote GPU (Modal)

`scripts/modal_app.py` runs any pipeline script in a Modal container. The image is built from
`uv.lock` on Python 3.12 + CUDA torch 2.14.1. Volumes hold `results/` (`neuro240-results`),
`data/cache/` (`neuro240-cache`) and `HF_HOME` (`neuro240-hf`), so model weights download
once. The default GPU is an A10G (24 GB; an L4 until 2026-11-27), which is ample for 2B-Base
in float32 (about 12 GB peak). Change it with `NEURO240_GPU`.

Measured 2026-11-06 with `scripts/smoke_test.py` (T-008), Qwen3.5-2B-Base on one L4,
~100-token prompts:

| dtype | Throughput (prompts/s, bs 1 / 16 / 32) | Peak memory | Right-pad max abs diff | p(" foo") on 4-shot toy prompt |
|---|---|---|---|---|
| bfloat16 | 12 / 60 / 56 | 6.1 GB | 0.25 | 0.702 |
| float32 | 11 / 19 / 18 | 12.2 GB | 2.0e-5 | 0.688 |
| (CPU float32, above) | — / ~2.3 / — | 13.1 GB | ~1e-5 | 0.69 |

The bf16 padding difference is rounding on large-magnitude residual dimensions. At values in the
hundreds, one bf16 step is already about 0.25–0.5. fp32 on the GPU is padding-invariant and
matches the CPU runs, at about a third of bf16's speed. Every prompt set currently in
`data/prompts/` (~83k prompts) is about 75 min of L4 time in fp32. See D-017 for the dtype choice.

Measured 2026-11-10 on an **A10G** (24 GB), float32, during the pilot (T-016): 8,448 prompts with
content-free calibration passes in 434 s of forward time, about 20 prompts/s, without activation
caching. At that rate the current main prompt sets (Exp 1: 56,400; Exp 2: 17,664) need roughly
an hour of forward time, plus activation writing. L4 capacity was unavailable that day (a job
queued for 25+ minutes without starting); `NEURO240_GPU=A10G` started immediately.

**Activation caching (T-020), measured on the Exp 2 val run of 2026-11-10** (2B-Base, A10G,
float32 forward, fp16 cache, positions `query_item` + `decision`, 25 states each): 8,448 prompts
took 288 s of forward time including the calibration passes (34 s per 1k prompts) and 1.73 GB on
the cache volume (205 MB per 1k prompts), matching the storage estimate above. The Exp 1
preliminary run (27,872 prompts, no activation cache) took 625 s of forward time.

**Demo-item states (T-027).** Stored once per demo context: the 27,872 Exp 1 val prompts have
13,933 contexts and 81,716 demo items. With query-item and decision states, a states run on
2B-Base is ~14 GB (5.7 + 8.4), all in memory before writing (the GPU container requests 48 GB);
on 9B-Base ~27 GB (15.1 + 11.4 with demo states every 2nd layer; the large container has 96 GB).

Transformers prints a warning that the Qwen3.5 linear-attention "fast path" is unavailable
(`flash-linear-attention` / `causal-conv1d` aren't installed). The torch reference path is exact,
just slower. Add those packages only if GPU throughput turns out to be the bottleneck, and log
that in D-017, because their kernels change numerics slightly.

## Jacobian-lens fitting

Not needed for the main plan, because pre-fitted lenses exist (see `docs/background/jacobian_lens.md`). Fit timing on CPU is recorded in the T-004 work log.
