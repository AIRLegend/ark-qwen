"""Router-only training for Qwen4's indexed-attention layers (base model frozen, no backprop through it).

Per step: one chat-formatted sequence; a no-grad forward captures each indexed layer's input; per layer, for
sampled queries (half uniform, half on assistant tokens) the teacher distribution P is the model's own attention
over the blocks its indexer selects (+ the query's unfinished block). With block keep-probabilities
r = sigmoid(mean of the block's token router logits) (sink / window / unfinished blocks: r = 1),
    loss = KL(P || r P / sum(r P)) = log sum(r P) - sum P log r
plus the budget loss pushing the mean r of evictable blocks to `keep`.

    python -m ark.qwen4.train --data data/qwen4 --steps 800 --out runs/q4_router
    python -m ark.qwen4.train --tiny --data data/qwen4 --steps 5      # CPU smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from ark.budget import BudgetController, budget_loss
from ark.qwen4.data import Sequences
from ark.qwen4.load import MODEL_ID
from ark.qwen4.model import BLOCK, convert, restore_attn_impl, router_state_dict, stable_topk, text_backbone


def query_positions(T, asst, n_uniform, n_asst, rng, min_pos):
    """Sorted query positions >= min_pos: n_uniform anywhere, n_asst on assistant tokens."""
    lo = min(min_pos, T - 1)
    qs = list(rng.integers(lo, T, size=n_uniform))
    ap = np.nonzero(asst[lo:])[0] + lo
    if len(ap):
        qs += list(rng.choice(ap, size=n_asst, replace=len(ap) < n_asst))
    return torch.tensor(sorted(qs))


def layer_loss(a, x, cos, sin, qpos, window):
    """KL between the frozen layer's attention P at the query positions and P reweighted by the router's block
    keep-probabilities r. Returns (loss, r of the evictable blocks [B, nb - 1], for the budget loss)."""
    B, T, _ = x.shape
    nb = T // BLOCK
    dev = x.device
    qpos = qpos.to(dev)
    n = qpos.numel()
    with torch.no_grad():
        q, k, _, _ = a.qkv(x, cos, sin)  # [B, H, T, hd], [B, G, T, hd]
        qi, ki = a.index_q_k(x, cos, sin)
        ik = a.compress(ki[:, : nb * BLOCK], cos[:, : nb * BLOCK], sin[:, : nb * BLOCK])
        s = a.index_scores(qi[:, qpos], ik)  # [B, n, nb]
        bidx = torch.arange(nb, device=dev)
        vis = BLOCK * (bidx[None] + 1) <= (qpos[:, None] + 1)
        sel = stable_topk(s.masked_fill(~vis, float("-inf")), a.group_budget)
        blk = torch.zeros(B, n, nb + 1, dtype=torch.bool, device=dev)
        blk.scatter_(-1, torch.where(sel >= 0, sel, nb), True)
        j = torch.arange(T, device=dev)
        tokmask = torch.zeros(B, n, T, dtype=torch.bool, device=dev)
        tokmask[..., : nb * BLOCK] = blk[..., :nb].repeat_interleave(BLOCK, -1)
        own = (j[None] >= BLOCK * ((qpos[:, None] + 1) // BLOCK)) & (j[None] <= qpos[:, None])
        tokmask |= own
        H, G, hd = q.shape[1], k.shape[1], q.shape[-1]
        qs = q[:, :, qpos].float().reshape(B, G, H // G, n, hd)
        logits = torch.einsum("bgrnd,bgtd->bgrnt", qs, k.float()) * a.scaling
        P = torch.softmax(logits.masked_fill(~tokmask[:, None, None], float("-inf")), -1)  # [B, G, R, n, T]
        # Never-evicted tokens for each query: sink block, blocks overlapping the last `window` tokens, own block.
        blk_of = (j // BLOCK)[None]
        protected = (blk_of == 0) | (BLOCK * (blk_of + 1) > (qpos[:, None] + 1 - window)) | own | (j[None] >= nb * BLOCK)

    lt = a.router_logits(x)  # [B, T] fp32, grad
    rb = torch.sigmoid(lt[:, : nb * BLOCK].reshape(B, nb, BLOCK).mean(-1))  # [B, nb]
    r_tok = torch.ones(B, T, device=dev)
    r_tok[:, : nb * BLOCK] = rb.repeat_interleave(BLOCK, -1)
    r = torch.where(protected[None], torch.ones_like(r_tok)[:, None], r_tok[:, None])  # [B, n, T]
    r = r[:, None, None].clamp_min(1e-6)  # [B, 1, 1, n, T]
    Z = (P * r).sum(-1).clamp_min(1e-30)
    kl = Z.log() - (P * r.log()).sum(-1)
    return kl.mean(), rb[:, 1:]  # block 0 is always kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--tiny", action="store_true", help="tiny random Qwen4 (CPU smoke test)")
    ap.add_argument("--data", default="data/qwen4")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--keep", type=float, default=0.3)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_uniform", type=int, default=32)
    ap.add_argument("--n_asst", type=int, default=32)
    ap.add_argument("--min_query_pos", type=int, default=1024)
    ap.add_argument("--lam_budget0", type=float, default=10.0)
    ap.add_argument("--lam_eta", type=float, default=2.0)
    ap.add_argument("--lam_max", type=float, default=200.0)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/q4_router")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    if args.tiny:
        from ark.qwen4.load import tiny_model
        model, device = tiny_model(attn="sdpa"), "cpu"
    else:
        from ark.qwen4.load import load_model
        model, device = load_model(args.model), "cuda"
    model.eval().requires_grad_(False)
    restore_attn_impl(model, "sdpa")
    init_bias = math.log(args.keep / (1 - args.keep))
    arks = convert(model, init_bias=init_bias)
    params = [p for a in arks for p in a.router.parameters()]
    for p in params:
        p.requires_grad_(True)
    print(f"{len(arks)} indexed layers, {sum(p.numel() for p in params)} router parameters", flush=True)

    data = Sequences(os.path.join(args.data, "train.npz"), seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(args.warmup * args.steps))
    ctl = BudgetController(target_lin=1 - args.keep, eta=args.lam_eta, lam0=args.lam_budget0, lam_max=args.lam_max)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, tokens = time.time(), 0
    for step in range(1, args.steps + 1):
        scale = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
        opt.param_groups[0]["lr"] = args.lr * scale
        ids, asst, src = data.sample()
        ids, asst = ids[: args.max_len], asst[: args.max_len]
        T = len(ids)
        for a in arks:
            a.capture = []
        with torch.no_grad():
            text_backbone(model)(input_ids=torch.from_numpy(ids)[None].to(device), use_cache=False)
        qpos = query_positions(T, asst, args.n_uniform, args.n_asst, rng, args.min_query_pos)
        kls, rbs, total = [], [], 0.0
        for a in arks:
            x, cos, sin = a.capture[0]
            a.capture = None
            kl, rb = layer_loss(a, x, cos, sin, qpos, args.window)
            total = total + kl / len(arks)
            kls.append(kl.item())
            rbs.append(rb[:, None])  # [B, 1, nb-1]: keep-probabilities of evictable blocks
        bud, c_lin = budget_loss(rbs, target_lin=1 - args.keep, tau=0.5)
        (total + ctl.lam * bud).backward()
        ctl.update(c_lin.mean().item())
        rsoft = [r.detach().flatten(1) for r in rbs]
        tokens += T
        if step % args.log_every == 0 or step == 1:
            rec = {"step": step, "kl": float(np.mean(kls)), "kl_per_layer": [round(v, 4) for v in kls], "T": T,
                   "src": src, "keep": float(torch.cat(rsoft, 1).mean()), "lam": ctl.lam, "lr": opt.param_groups[0]["lr"],
                   "tok_per_s": tokens / (time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d} | kl {rec['kl']:.4f} | keep {rec['keep']:.3f} | lam {ctl.lam:.1f} | T {T} "
                  f"| {rec['tok_per_s']:.0f} tok/s", flush=True)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if args.save_every and step % args.save_every == 0:
            torch.save(router_state_dict(model), os.path.join(args.out, f"router_step{step}.pt"))
    torch.save(router_state_dict(model), os.path.join(args.out, "router.pt"))
    print("saved", os.path.join(args.out, "router.pt"))


if __name__ == "__main__":
    main()
