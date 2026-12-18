import os

import numpy as np
import torch


class PackedTokens:
    """Random or sequential batches from a packed uint32 .bin file."""

    def __init__(self, path: str, seq_len: int, seed: int = 0):
        flat = np.memmap(path, dtype=np.uint32, mode="r")
        n = len(flat) // seq_len
        self.data = flat[: n * seq_len].reshape(n, seq_len)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.data)

    def random_batch(self, batch: int) -> torch.Tensor:
        idx = self.rng.integers(0, len(self.data), size=batch)
        return torch.from_numpy(self.data[np.sort(idx)].astype(np.int64))

    def sequential(self, batch: int, limit: int | None = None):
        n = len(self.data) if limit is None else min(limit, len(self.data))
        for s in range(0, n, batch):
            yield torch.from_numpy(self.data[s : min(n, s + batch)].astype(np.int64))


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
