"""Stage 1: layer-wise attention transfer into the Ark layers (Qwen frozen).

For every batch:
  1. run the frozen model with routing "all_kv" (= original Qwen) and capture, for each of the 6 attention
     layers, its input hidden states, position embeddings and output;
  2. for each layer independently, run the Ark layer (learned routing) on the captured input and minimise
        relative MSE(ark_out, original_out)  -> LoRA, decay, linear-branch norms and bias
      + lam_approx * KL router loss          -> router only
  3. add the budget loss pooled over all layers and KV groups (router only), adaptive lambda.

Smoke test on a laptop:
  python -m ark.qwen35.train_stage1 --data data/smoke --seq_len 512 --batch 2 --steps 30 --out runs/smoke_stage1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from ark.qwen35.convert import (ark_state_dict, calibrate_linear_mass, calibrate_routers, convert_to_ark,
                              freeze_all_but_ark, load_qwen, set_policy)
from ark.qwen35.data import PackedTokens, ensure_dir, pick_device
from ark.budget import BudgetController, budget_loss
from ark.qwen35.synthetic import MixedBatches


def capture_teacher(model, arks, input_ids):
    """Forward the original model; return {ark: (hidden_states, position_embeddings, output)}."""
    cap, handles = {}, []

    def hook(mod, args, kwargs, output):
        cap[mod] = (kwargs["hidden_states"].detach(),
                    tuple(t.detach() for t in kwargs["position_embeddings"]),
                    output[0].detach())

    for a in arks:
        handles.append(a.register_forward_hook(hook, with_kwargs=True))
    set_policy(model, "all_kv")
    with torch.no_grad():
        model.model(input_ids=input_ids, use_cache=False)  # backbone only: skip the LM head
    for h in handles:
        h.remove()
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--data", default="data/smoke")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--router_lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--keep", type=float, default=0.1, help="target fraction of entries kept in the KV cache")
    ap.add_argument("--window", type=int, default=64, help="always-exact local window (fixed memory)")
    ap.add_argument("--n_sink", type=int, default=4, help="always-exact first tokens (attention sinks)")
    ap.add_argument("--lam_approx", type=float, default=1.0)
    ap.add_argument("--lam_budget0", type=float, default=10.0, help="initial budget-loss weight")
    ap.add_argument("--lam_eta", type=float, default=5.0, help="budget controller step size")
    ap.add_argument("--lam_max", type=float, default=1000.0)
    ap.add_argument("--n_queries", type=int, default=10)
    ap.add_argument("--synthetic_frac", type=float, default=0.2, help="share of sequences that are synthetic retrieval")
    ap.add_argument("--n_answer_queries", type=int, default=16, help="extra router-loss queries at answer positions")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--init_decay", type=float, default=0.999)
    ap.add_argument("--scalar_lr", type=float, default=1e-2, help="lr for lin_bias and decay gate")
    ap.add_argument("--query_chunk", type=int, default=1024)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/stage1")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(
        args.dtype, torch.bfloat16 if device == "cuda" else torch.float32)
    ensure_dir(args.out)
    json.dump(vars(args) | {"resolved_device": device, "resolved_dtype": str(dtype)},
              open(os.path.join(args.out, "args.json"), "w"), indent=2)

    model, tok = load_qwen(args.model, dtype=dtype, device=device)
    arks = convert_to_ark(model, lora_rank=args.lora_rank, init_decay=args.init_decay, query_chunk=args.query_chunk)
    for a in arks:
        a.n_router_queries = args.n_queries
    freeze_all_but_ark(model)

    data = PackedTokens(os.path.join(args.data, "train.bin"), args.seq_len, seed=args.seed)
    make_batch = MixedBatches(data, tok, args.seq_len, args.batch, args.synthetic_frac, args.n_answer_queries,
                              seed=args.seed)
    calib = data.random_batch(args.batch).to(device)
    calibrate_routers(model, calib, keep_frac=args.keep)
    calibrate_linear_mass(model, calib, window=args.window, n_sink=args.n_sink)
    print("lin_bias after mass calibration:", [round(a.lin_bias.mean().item(), 2) for a in arks])

    router_params = [p for a in arks for p in a.router.parameters()]
    scalar_params = [p for a in arks for p in [a.lin_bias, *a.decay.parameters()]]
    other_params = [p for a in arks for p in a.ark_parameters()
                    if all(p is not q for q in router_params + scalar_params)]
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": router_params, "lr": args.router_lr, "weight_decay": 0.0},
        {"params": scalar_params, "lr": args.scalar_lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.95))
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = max(1, int(args.warmup * args.steps))
    ctl = BudgetController(target_lin=1 - args.keep, eta=args.lam_eta, lam0=args.lam_budget0, lam_max=args.lam_max)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, tokens, n_syn_total = time.time(), 0, 0

    for step in range(1, args.steps + 1):
        scale = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * scale

        ids, extra_q, n_syn = make_batch()
        ids = ids.to(device)
        cap = capture_teacher(model, arks, ids)

        for a in arks:
            a.policy, a.linear_branch, a.compute_router_loss = "learned", True, True
            a.policy_kwargs = {"window": args.window, "n_sink": args.n_sink}
            a.extra_query_positions = extra_q
        stats = {"mse": [], "approx": [], "keep": []}
        for a in arks:
            h, pe, tgt = cap[a]
            out = a(hidden_states=h, position_embeddings=pe)[0].float()
            tgt = tgt.float()
            mse = (out - tgt).pow(2).mean() / tgt.pow(2).mean().clamp_min(1e-12)
            approx = a.stash["approx_loss"]
            (mse + args.lam_approx * approx).backward()
            stats["mse"].append(mse.item())
            stats["approx"].append(approx.item())
            stats["keep"].append(a.stash["route"].float().mean().item())

        # Budget loss pooled over all layers/groups; router scores recomputed (cheap) on the captured inputs.
        r_soft = [torch.sigmoid(a.router(cap[a][0].float())).transpose(1, 2) for a in arks]
        bud, c_lin = budget_loss(r_soft, target_lin=1 - args.keep, tau=arks[0].tau)
        (ctl.lam * bud).backward()

        torch.nn.utils.clip_grad_norm_(other_params + router_params + scalar_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        ctl.update(c_lin.mean().item())
        tokens += ids.numel()
        n_syn_total += n_syn

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {
                "step": step,
                "mse": sum(stats["mse"]) / len(arks),
                "mse_per_layer": [round(x, 4) for x in stats["mse"]],
                "approx": sum(stats["approx"]) / len(arks),
                "budget": bud.item(),
                "lambda": ctl.lam,
                "keep": 1 - c_lin.mean().item(),
                "keep_per_layer": [round(x, 3) for x in stats["keep"]],
                "lr": opt.param_groups[0]["lr"],
                "tok_per_s": tokens / (time.time() - t0),
                "synthetic_seqs": n_syn_total,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:5d} | mse {rec['mse']:.4f} | kl {rec['approx']:.4f} | keep {rec['keep']:.3f} "
                  f"| lam {ctl.lam:.2f} | {rec['tok_per_s']:.0f} tok/s", flush=True)
        if args.save_every and step % args.save_every == 0:
            torch.save(ark_state_dict(model), os.path.join(args.out, f"ark_step{step}.pt"))

    torch.save(ark_state_dict(model), os.path.join(args.out, "ark.pt"))
    print("saved", os.path.join(args.out, "ark.pt"))


if __name__ == "__main__":
    main()
