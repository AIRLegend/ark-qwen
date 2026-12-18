"""Load Qwen3.5, swap its full-attention layers for ArkAttention, and switch routing policies."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import POLICIES, ArkAttention

MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"


def load_qwen(model_id: str = MODEL_ID, dtype=torch.float32, device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(model_id)
    return model.to(device).eval(), tok


def decoder_layers(model: nn.Module):
    # Qwen3_5ForCausalLM -> .model.layers ; be tolerant of wrappers.
    m = model
    while not hasattr(m, "layers"):
        m = m.model
    return m.layers


def convert_to_ark(model: nn.Module, **ark_kwargs) -> list[ArkAttention]:
    """Replace every full-attention layer's self_attn by an ArkAttention wrapping it. Returns the Ark modules."""
    hidden = model.config.get_text_config().hidden_size if hasattr(model.config, "get_text_config") else model.config.hidden_size
    arks = []
    for layer in decoder_layers(model):
        if getattr(layer, "block_type", None) == "full_attention":
            base = layer.self_attn
            ark = ArkAttention(base, hidden, **ark_kwargs)
            ark.to(device=next(base.parameters()).device)  # Ark params stay fp32
            layer.self_attn = ark
            arks.append(ark)
    # No KV cache for Ark layers: make every caller (incl. lm-eval / generate) run without one.
    model.config.use_cache = False
    if hasattr(model.config, "get_text_config"):
        model.config.get_text_config().use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = False
    return arks


def ark_modules(model: nn.Module) -> list[ArkAttention]:
    return [m for m in model.modules() if isinstance(m, ArkAttention)]


def freeze_all_but_ark(model: nn.Module) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for ark in ark_modules(model):
        for p in ark.ark_parameters():
            p.requires_grad_(True)
            params.append(p)
    return params


def set_policy(model: nn.Module, policy: str, linear_branch: bool = True, **policy_kwargs):
    """policy_kwargs: keep_frac, seed (random), window / n_sink (fixed exact local memory; for "streaming"
    window defaults to keep_frac * T and n_sink to 4)."""
    assert policy in POLICIES, policy
    for ark in ark_modules(model):
        ark.policy = policy
        ark.linear_branch = linear_branch
        ark.policy_kwargs = dict(policy_kwargs)


def _backbone(model: nn.Module) -> nn.Module:
    """The decoder without the LM head (calibration only needs hidden states)."""
    return getattr(model, "model", model)


@torch.no_grad()
def calibrate_routers(model: nn.Module, input_ids: torch.Tensor, keep_frac: float, sequential: bool = False,
                      **policy_kwargs):
    """Set each router's bias so that a fraction keep_frac of entries is retained on this batch.

    sequential=False: one pass with every Ark layer in all_linear mode (cheap; right for stage-1 init, where
    each layer is trained on teacher inputs anyway).
    sequential=True: calibrate layer by layer with the earlier layers already running the learned routing
    (policy_kwargs: window, n_sink), so each router sees the inputs it gets at inference. Use this for eval."""
    arks = ark_modules(model)
    if sequential:
        set_policy(model, "learned", **policy_kwargs)
        for a in arks:
            a.record_router_logits = True
            _backbone(model)(input_ids=input_ids, use_cache=False)  # layers before `a` are already calibrated
            logits = a.stash["router_logits"] - a.router.bias.view(1, -1, 1)
            flat = logits.transpose(0, 1).reshape(a.n_kv, -1).float().cpu()
            q = torch.quantile(flat, 1 - keep_frac, dim=1)
            a.router.bias.copy_((torch.logit(torch.tensor(a.tau)) - q).to(a.router.bias))
            a.record_router_logits = False
        return
    saved = [(a.policy, a.record_router_logits) for a in arks]
    for a in arks:
        a.policy, a.record_router_logits = "all_linear", True  # cheap path that still computes router logits
    model(input_ids=input_ids, use_cache=False)
    for a, (pol, rec) in zip(arks, saved):
        logits = a.stash["router_logits"] - a.router.bias.view(1, -1, 1)  # [B, G, T], bias removed
        flat = logits.transpose(0, 1).reshape(a.n_kv, -1).float().cpu()
        q = torch.quantile(flat, 1 - keep_frac, dim=1)
        # sigmoid(logit) > tau  <=>  logit > logit(tau); shift so the (1-keep) quantile sits at logit(tau).
        thr = torch.logit(torch.tensor(a.tau))
        a.router.bias.copy_((thr - q).to(a.router.bias))
        a.policy, a.record_router_logits = pol, rec


@torch.no_grad()
def calibrate_linear_mass(model: nn.Module, input_ids: torch.Tensor, **policy_kwargs):
    """Set each head's lin_bias so the linear branch starts with the teacher's mass on the entries it holds.
    Uses the routing given by policy_kwargs (call after calibrate_routers)."""
    arks = ark_modules(model)
    set_policy(model, "learned", **policy_kwargs)
    for a in arks:
        a.calibrate_mass = True
    model(input_ids=input_ids, use_cache=False)
    for a in arks:
        a.calibrate_mass = False
        off = a.stash["mass_offset"]
        a.lin_bias.copy_(torch.where(torch.isnan(off), a.lin_bias, off.to(a.lin_bias)))


def ark_state_dict(model: nn.Module) -> dict:
    """Only the new Ark parameters (small), keyed by layer index."""
    return {
        f"{a.layer_idx}.{n}": p.detach().cpu()
        for a in ark_modules(model)
        for n, p in a.named_parameters()
        if not n.startswith("base.")
    }


def load_ark_state_dict(model: nn.Module, sd: dict):
    by_layer = {a.layer_idx: a for a in ark_modules(model)}
    for key, val in sd.items():
        idx, name = key.split(".", 1)
        param = dict(by_layer[int(idx)].named_parameters())[name]
        param.data.copy_(val.to(param))
