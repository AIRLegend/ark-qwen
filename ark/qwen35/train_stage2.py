"""Stage 2: end-to-end distillation of the whole converted model from the original Qwen (same weights, all_kv).

  student = Ark model (learned routing + window/sinks + linear state), hard routing
  teacher = the SAME module with policy "all_kv" (exactly the original Qwen3.5), run under no_grad
  loss    = cross-entropy of the student against the teacher's top-k next-token distribution
            (+ the router's own losses, which reach the router only, as in stage 1)

Only the Ark parameters train (Qwen stays frozen); gradients flow through the whole frozen backbone, so
gradient checkpointing is on. Same data mix as stage 1 (FineWeb-Edu + synthetic retrieval): on synthetic rows
the teacher's predictions carry the retrieval signal end to end.

Smoke test (laptop):  python -m ark.qwen35.train_stage2 --init runs/smoke_stage1/ark.pt --data data/smoke --seq_len 256 --batch 2 \
                  --steps 5 --device mps --out runs/smoke_stage2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from ark.qwen35.convert import (ark_state_dict, convert_to_ark, freeze_all_but_ark, load_ark_state_dict,
                              load_qwen, set_policy)
from ark.qwen35.data import PackedTokens, ensure_dir, pick_device
from ark.budget import BudgetController, budget_loss
from ark.qwen35.synthetic import MixedBatches


def topk_distill_loss(student_logits, t_vals, t_idx, chunk: int = 512):
    """-sum_k p_teacher(k) log p_student(k) over the teacher's top-k tokens, averaged over positions.
    Computed in sequence chunks to bound the fp32 log-softmax memory over the 248k vocabulary."""
    B, T, _ = student_logits.shape
    total = student_logits.new_zeros((), dtype=torch.float32)
    for s in range(0, T, chunk):
        lp = F.log_softmax(student_logits[:, s:s + chunk].float(), dim=-1)
        p_t = torch.softmax(t_vals[:, s:s + chunk].float(), dim=-1)  # renormalised over top-k
        total = total - (p_t * lp.gather(-1, t_idx[:, s:s + chunk])).sum()
    return total / (B * T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--init", required=True, help="stage-1 Ark params (ark.pt)")
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000, help="optimizer steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scalar_lr", type=float, default=3e-3)
    ap.add_argument("--router_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--keep", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--lam_approx", type=float, default=1.0)
    ap.add_argument("--lam_budget0", type=float, default=50.0)
    ap.add_argument("--lam_eta", type=float, default=5.0)
    ap.add_argument("--synthetic_frac", type=float, default=0.2)
    ap.add_argument("--n_answer_queries", type=int, default=16)
    ap.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/stage2")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ensure_dir(args.out)
    json.dump(vars(args) | {"resolved_device": device}, open(os.path.join(args.out, "args.json"), "w"), indent=2)

    model, tok = load_qwen(args.model, dtype=dtype, device=device)
    arks = convert_to_ark(model)
    load_ark_state_dict(model, torch.load(args.init, map_location="cpu"))
    params = freeze_all_but_ark(model)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    router = [p for a in arks for p in a.router.parameters()]
    scalars = [p for a in arks for p in [a.lin_bias, *a.decay.parameters()]]
    others = [p for p in params if all(p is not q for q in router + scalars)]
    opt = torch.optim.AdamW([{"params": others, "lr": args.lr}, {"params": router, "lr": args.router_lr},
                             {"params": scalars, "lr": args.scalar_lr}], betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = max(1, int(args.warmup * args.steps))
    ctl = BudgetController(target_lin=1 - args.keep, eta=args.lam_eta, lam0=args.lam_budget0, lam_max=1000.0)

    data = PackedTokens(os.path.join(args.data, "train.bin"), args.seq_len, seed=args.seed + 7)
    batches = MixedBatches(data, tok, args.seq_len, args.batch, args.synthetic_frac, args.n_answer_queries,
                           seed=args.seed + 7)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, tokens = time.time(), 0

    for step in range(1, args.steps + 1):
        scale = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * scale
        acc = {"kd": 0.0, "approx": 0.0, "keep": 0.0, "agree": 0.0}
        for _ in range(args.grad_accum):
            ids, extra_q, _ = batches()
            ids = ids.to(device)
            # Teacher: exactly the original model.
            set_policy(model, "all_kv")
            with torch.no_grad():
                t_logits = model(input_ids=ids, use_cache=False).logits
                t_vals, t_idx = t_logits.float().topk(args.topk, dim=-1)
                t_top1 = t_idx[..., 0]
                del t_logits
            # Student.
            set_policy(model, "learned", linear_branch=True, window=args.window, n_sink=args.n_sink)
            for a in arks:
                a.compute_router_loss, a.extra_query_positions = True, extra_q
            s_logits = model(input_ids=ids, use_cache=False).logits
            kd = topk_distill_loss(s_logits, t_vals, t_idx)
            with torch.no_grad():  # teacher entropy over its top-k, so kd - H = KL (for logging only)
                p_t = torch.softmax(t_vals, -1)
                h_t = -(p_t * p_t.clamp_min(1e-30).log()).sum(-1).mean()
            approx = sum(a.stash["approx_loss"] for a in arks) / len(arks)
            bud, c_lin = budget_loss([a.stash["r_soft"] for a in arks], target_lin=1 - args.keep, tau=arks[0].tau)
            ((kd + args.lam_approx * approx + ctl.lam * bud) / args.grad_accum).backward()
            acc["kd"] += (kd.item() - h_t.item()) / args.grad_accum
            acc["approx"] += approx.item() / args.grad_accum
            acc["keep"] += (1 - c_lin.mean().item()) / args.grad_accum
            acc["agree"] += (s_logits.argmax(-1) == t_top1).float().mean().item() / args.grad_accum
            tokens += ids.numel()
            del s_logits
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ctl.update(1 - acc["keep"])

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {"step": step, **acc, "lambda": ctl.lam, "lr": opt.param_groups[0]["lr"],
                   "tok_per_s": tokens / (time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d} | KL(teacher||student) {acc['kd']:.4f} | top1 agree {acc['agree']:.3f} | kl {acc['approx']:.4f} "
                  f"| keep {acc['keep']:.3f} | lam {ctl.lam:.1f} | {rec['tok_per_s']:.0f} tok/s", flush=True)
        if args.save_every and step % args.save_every == 0:
            torch.save(ark_state_dict(model), os.path.join(args.out, f"ark_step{step}.pt"))

    torch.save(ark_state_dict(model), os.path.join(args.out, "ark.pt"))
    print("saved", os.path.join(args.out, "ark.pt"))


if __name__ == "__main__":
    main()
