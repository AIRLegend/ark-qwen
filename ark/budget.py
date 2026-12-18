"""Router budget loss and the adaptive budget weight (paper Sec. 3.2, Eq. 9)."""

from __future__ import annotations

import torch


def budget_loss(r_soft_list: list[torch.Tensor], target_lin: float, tau: float = 0.5):
    """One-sided penalty on the per-sequence linear fraction, pooled over all layers and KV groups.

    r_soft_list: router scores [B, G, T] from each Ark layer. Forward uses the hard indicator
    1[r <= tau]; gradients flow through the surrogate 1 - r (straight-through).
    Returns (loss, realised linear fraction per sequence [B]).
    """
    per_seq = []
    for r in r_soft_list:
        hard = (r <= tau).float()
        soft = 1.0 - r
        ste = hard + soft - soft.detach()
        per_seq.append(ste.flatten(1))
    c_lin = torch.cat(per_seq, dim=1).mean(1)  # [B]
    loss = (target_lin - c_lin).clamp_min(0).pow(2).mean()
    return loss, c_lin.detach()


class BudgetController:
    """lambda <- clip(lambda + eta * EMA(target - realised), 0, lambda_max)."""

    def __init__(self, target_lin: float, eta: float = 1.0, ema: float = 0.9, lam0: float = 1.0, lam_max: float = 100.0):
        self.target, self.eta, self.beta, self.lam, self.lam_max = target_lin, eta, ema, lam0, lam_max
        self.avg = 0.0

    def update(self, realised_lin: float) -> float:
        self.avg = self.beta * self.avg + (1 - self.beta) * (self.target - realised_lin)
        self.lam = min(max(self.lam + self.eta * self.avg, 0.0), self.lam_max)
        return self.lam
