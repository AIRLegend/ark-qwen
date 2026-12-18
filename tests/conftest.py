import copy

import pytest
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from ark.qwen35.convert import convert_to_ark


def tiny_config():
    # Same structure as Qwen3.5-0.8B (hybrid, GQA, gated attention, partial mRoPE), scaled down.
    return Qwen3_5TextConfig(
        vocab_size=101,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        attn_implementation="eager",
    )


@pytest.fixture
def tiny_pair():
    """(original model, Ark-converted copy, ark modules), fp32 on CPU, eval mode."""
    torch.manual_seed(0)
    orig = Qwen3_5ForCausalLM(tiny_config()).eval()
    ark_model = copy.deepcopy(orig)
    arks = convert_to_ark(ark_model, lora_rank=8, query_chunk=64)
    # Make the new parameters non-trivial so tests exercise them.
    with torch.no_grad():
        for a in arks:
            for p in (a.q_lora_B.weight, a.k_lora_B.weight, a.decay.weight):
                p.normal_(std=0.05)
            a.lin_bias.normal_(std=0.5)
            a.router.weight.normal_(std=0.5)
    return orig, ark_model, arks


def rope(model, x):
    B, T, _ = x.shape
    pos = torch.arange(T)[None, None].expand(3, B, T)
    return model.model.rotary_emb(x, pos)
