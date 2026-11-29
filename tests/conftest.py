"""Shared fixtures."""

import pytest
import torch

from icl_geometry.models.loading import LoadedModel


@pytest.fixture(scope="session")
def tiny():
    """A tiny randomly initialised Llama with the GPT-2 tokenizer: exact positions and
    bookkeeping without Qwen weights (skips if the tokenizer can't be loaded)."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        try:
            tok = transformers.AutoTokenizer.from_pretrained("gpt2")
        except OSError:
            pytest.skip("gpt2 tokenizer not available")
    tok.padding_side = "right"
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=3, num_attention_heads=4,
                                   num_key_value_heads=4, max_position_embeddings=256)
    model = transformers.LlamaForCausalLM(cfg).eval()
    return LoadedModel("tiny", model, tok, torch.device("cpu"), torch.float32)
