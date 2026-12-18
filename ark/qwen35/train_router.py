"""Router-only fine-tune: teach the router which tokens later questions need, on a data mix that includes
semi-structured entity pages (SyntheticRecords), starting from a trained Ark checkpoint.

Only router weights train (2 x hidden + 2 per layer). Loss = the paper's router losses: L_approx (KL of the
original attention vs the routed mixture at sampled + answer queries) + adaptive budget loss. No readout or LM
head is needed, so a step is one frozen teacher pass plus six cheap projections.

Smoke test (laptop):  python -m ark.qwen35.train_router --init runs/stage2/ark.pt --data data/smoke --seq_len 1024 --batch 2 \
                  --steps 20 --device mps --out runs/smoke_router_ft
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from ark.qwen35.convert import ark_state_dict, convert_to_ark, load_ark_state_dict, load_qwen
from ark.qwen35.data import PackedTokens, ensure_dir, pick_device
from ark.budget import BudgetController, budget_loss
from ark.qwen35.synthetic import MixedBatches
from ark.qwen35.train_stage1 import capture_teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--router_lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--keep", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_sink", type=int, default=4)
    ap.add_argument("--lam_budget0", type=float, default=50.0)
    ap.add_argument("--lam_eta", type=float, default=5.0)
    ap.add_argument("--lam_max", type=float, default=1000.0)
    ap.add_argument("--n_queries", type=int, default=10)
    ap.add_argument("--synthetic_frac", type=float, default=0.2, help="needle-style synthetic rows")
    ap.add_argument("--record_frac", type=float, default=0.4, help="structured entity-page rows")
    ap.add_argument("--hard_frac", type=float, default=0.0, help="look-alike facts with long identifiers")
    ap.add_argument("--n_answer_queries", type=int, default=16)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/router_ft")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(
        args.dtype, torch.bfloat16 if device == "cuda" else torch.float32)
    ensure_dir(args.out)
    json.dump(vars(args) | {"resolved_device": device}, open(os.path.join(args.out, "args.json"), "w"), indent=2)

    model, tok = load_qwen(args.model, dtype=dtype, device=device)
    arks = convert_to_ark(model)
    load_ark_state_dict(model, torch.load(args.init, map_location="cpu"))
    for p in model.parameters():
        p.requires_grad_(False)
    router_params = [p for a in arks for p in a.router.parameters()]
    for p in router_params:
        p.requires_grad_(True)
    for a in arks:
        a.n_router_queries = args.n_queries

    data = PackedTokens(os.path.join(args.data, "train.bin"), args.seq_len, seed=args.seed)
    make_batch = MixedBatches(data, tok, args.seq_len, args.batch, args.synthetic_frac, args.n_answer_queries,
                              seed=args.seed, record_frac=args.record_frac, hard_frac=args.hard_frac)
    opt = torch.optim.AdamW(router_params, lr=args.router_lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(args.warmup * args.steps))
    ctl = BudgetController(target_lin=1 - args.keep, eta=args.lam_eta, lam0=args.lam_budget0, lam_max=args.lam_max)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, tokens = time.time(), 0

    for step in range(1, args.steps + 1):
        scale = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
        opt.param_groups[0]["lr"] = args.router_lr * scale

        ids, extra_q, _ = make_batch()
        ids = ids.to(device)
        cap = capture_teacher(model, arks, ids)
        approx_l = []
        for a in arks:
            a.policy, a.linear_branch = "learned", True
            a.policy_kwargs = {"window": args.window, "n_sink": args.n_sink}
            a.extra_query_positions = extra_q
            h, pe, _ = cap[a]
            p = a.project(h, pe)
            a.route(p, *h.shape[:2], h.device)  # sets the window / sinks the loss excludes
            approx = a.router_approx_loss(p)
            approx.backward()
            approx_l.append(approx.item())
            a.extra_query_positions = None
        r_soft = [torch.sigmoid(a.router(cap[a][0].float())).transpose(1, 2) for a in arks]
        bud, c_lin = budget_loss(r_soft, target_lin=1 - args.keep, tau=arks[0].tau)
        (ctl.lam * bud).backward()
        torch.nn.utils.clip_grad_norm_(router_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ctl.update(c_lin.mean().item())
        tokens += ids.numel()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {"step": step, "approx": sum(approx_l) / len(arks), "approx_per_layer": [round(x, 4) for x in approx_l],
                   "keep": 1 - c_lin.mean().item(), "lambda": ctl.lam, "lr": opt.param_groups[0]["lr"],
                   "tok_per_s": tokens / (time.time() - t0)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d} | kl {rec['approx']:.4f} | keep {rec['keep']:.3f} | lam {ctl.lam:.1f} "
                  f"| {rec['tok_per_s']:.0f} tok/s", flush=True)
        if args.save_every and step % args.save_every == 0:
            torch.save(ark_state_dict(model), os.path.join(args.out, f"ark_step{step}.pt"))

    torch.save(ark_state_dict(model), os.path.join(args.out, "ark.pt"))
    print("saved", os.path.join(args.out, "ark.pt"))


if __name__ == "__main__":
    main()
