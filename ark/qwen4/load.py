"""Loading Qwen4-35B-A3B (checking every checkpoint weight was loaded), its tokenizer, and a tiny random model of the
same architecture for CPU tests."""
from __future__ import annotations

import torch

MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
TOKENIZER_ID = "Qwen/Qwen4-35B-A3B"  # the FP8 repo has no tokenizer-compat folder


def load_model(model_id: str = MODEL_ID, device: str = "cuda", attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    kw = dict(dtype=torch.bfloat16, device_map=device, attn_implementation=attn, output_loading_info=True)
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        try:
            model, info = cls.from_pretrained(model_id, **kw)
        except Exception as e:  # noqa: BLE001  (the checkpoint may only load as one of the two classes)
            print(f"[load] {cls.__name__} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        missing = [k for k in info.get("missing_keys", []) if "router" not in k]
        if missing:
            print(f"[load] {cls.__name__}: {len(missing)} missing weights, e.g. {missing[:5]}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        return model.eval().requires_grad_(False)
    raise RuntimeError("could not load all weights of " + model_id)


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_ID, subfolder="tokenizer-compat")


def chat_ids(tok, user: str, assistant_prefix: str = "", system: str | None = None, think: bool = False) -> list[int]:
    """Qwen4 chat template for one user turn; thinking off unless `think`."""
    sys_turn = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    start = "<think>\n" if think else "<think></think>"
    text = f"{sys_turn}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{start}{assistant_prefix}"
    return tok(text, add_special_tokens=False)["input_ids"]


def tiny_config(budget: int = 64, layers: int = 8, vocab: int | None = None):
    """Qwen4-35B-A3B's configuration with toy sizes (3 DeltaNet layers per indexed-attention layer, as in the
    real model)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(TOKENIZER_ID).get_text_config()
    d = cfg.to_dict()
    d.update(hidden_size=128, num_hidden_layers=layers, num_attention_heads=8, num_key_value_heads=2, head_dim=32,
             layer_types=(["linear_attention"] * 3 + ["indexed_attention"]) * (layers // 4),
             linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=8,
             moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
             hc_lowrank=16, ple_embed_dim=64, ple_layer_ids=[2], ngram_vocab_size_base=4096, heads_per_ngram=2,
             make_ngram_vocab_size_divisible_by=64, split_ngram_parts=4,
             indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=budget,
             num_mtp_layers=0, mtp_num_hidden_layers=0)
    if vocab:
        d["vocab_size"] = vocab
    for k in ("architectures", "transformers_version", "_name_or_path", "model_type"):
        d.pop(k, None)
    return type(cfg)(**d)


def tiny_model(seed: int = 0, attn: str = "eager", **kw):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    torch.manual_seed(seed)
    cfg = tiny_config(**kw)
    cfg._attn_implementation = attn
    return Qwen4MoeForCausalLM(cfg).eval()
