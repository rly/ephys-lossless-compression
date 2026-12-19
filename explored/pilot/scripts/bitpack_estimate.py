"""Exact size of a delta + zigzag + per-block bit-packing layout, for several block lengths."""
import sys
from pathlib import Path

import numpy as np

SEGS = Path(sys.argv[1])
CHUNK = 30_000
for B in (16, 32, 64, 128, 256):
    raw = bits = 0
    for seg in sorted(SEGS.glob("*.npy")):
        x = np.load(seg).astype(np.int32)
        for i in range(0, x.shape[0], CHUNK):
            c = x[i:i + CHUNK]
            e = np.diff(c, axis=0, prepend=0)
            u = (e << 1) ^ (e >> 31)
            n = (len(u) // B) * B
            blocks = u[:n].reshape(n // B, B, -1).max(axis=1)
            w = np.ceil(np.log2(blocks + 1))
            tail = np.ceil(np.log2(u[n:].max(axis=0) + 1)) * (len(u) - n) if n < len(u) else 0
            bits += (w * B).sum() + 8 * w.size + np.sum(tail)
            raw += c.size * 16
    print(f"block {B:4d}: {bits / (raw / 16):.2f} bits/sample, ratio {raw / bits:.2f}")
