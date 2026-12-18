"""Exact per-sequence memory (number of stored values) for Qwen3.5-0.8B and each variant.

Counts what decoding must carry after T tokens: KV entries of the 6 attention layers, Ark's linear states,
and the 18 Gated DeltaNet layers' recurrent + convolution states (fixed size).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QwenDims:
    n_attn_layers: int = 6
    n_kv: int = 2
    head_dim: int = 256
    n_gdn_layers: int = 18
    gdn_heads: int = 16
    gdn_k: int = 128
    gdn_v: int = 128
    conv_kernel: int = 4

    @property
    def kv_values_per_token(self) -> int:  # all attention layers, keys + values
        return self.n_attn_layers * self.n_kv * self.head_dim * 2

    @property
    def gdn_state(self) -> int:
        conv_dim = self.gdn_heads * self.gdn_k * 2 + self.gdn_heads * self.gdn_v
        per_layer = self.gdn_heads * self.gdn_k * self.gdn_v + conv_dim * (self.conv_kernel - 1)
        return self.n_gdn_layers * per_layer

    @property
    def ark_linear_state(self) -> int:  # S (d x d) + z (d) per KV group
        return self.n_attn_layers * self.n_kv * (self.head_dim * self.head_dim + self.head_dim)


DIMS = QwenDims()


def memory(T: int, kv_entries_per_group: float, linear_state: bool, dims: QwenDims = DIMS) -> dict:
    """kv_entries_per_group: average number of tokens held in each KV group's cache after T tokens."""
    kv = kv_entries_per_group * dims.n_attn_layers * dims.n_kv * dims.head_dim * 2
    lin = dims.ark_linear_state if linear_state else 0
    total = kv + lin + dims.gdn_state
    return {"T": T, "kv": kv, "ark_state": lin, "gdn_state": dims.gdn_state, "total": total}


def variant_entries(T: int, keep: float, window: int, n_sink: int) -> float:
    """Matched budget used for every compressed variant: keep*T retained + local window + sinks."""
    return min(T, keep * T + window + n_sink)


if __name__ == "__main__":
    for T in (2048, 8192, 32768, 131072):
        full = memory(T, T, False)["total"]
        ark = memory(T, variant_entries(T, 0.1, 64, 4), True)["total"]
        print(f"T={T:>6}: original {full / 1e6:8.1f}M  ark@10% {ark / 1e6:7.1f}M  ({full / ark:.1f}x smaller)")
