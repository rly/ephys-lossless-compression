"""Effect of zigzag: per-channel time delta, with and without zigzag, then byte shuffle + zstd1 (blosc2)."""
import sys
from pathlib import Path

import blosc2
import numpy as np

blosc2.set_nthreads(1)
cp = dict(codec=blosc2.Codec.ZSTD, clevel=1, filters=[blosc2.Filter.SHUFFLE], typesize=2, nthreads=1)
res = {}
for seg in sorted(Path(sys.argv[1]).glob("*.npy")):
    x = np.load(seg)
    for i in range(0, x.shape[0], 30000):
        c = x[i:i + 30000]
        e = np.diff(c, axis=0, prepend=np.int16(0))  # time-major, per-channel delta
        z = ((e << 1) ^ (e >> 15)).view(np.uint16)
        for name, a in (("delta, no zigzag", e), ("delta + zigzag", z)):
            a = np.ascontiguousarray(a)
            hi = (a.view(np.uint16) >> 8).astype(np.uint8)
            _, n = np.unique(hi, return_counts=True)
            r = res.setdefault(name, [0, 0, 0.0])
            r[0] += c.nbytes; r[1] += len(blosc2.compress2(a, **cp)); r[2] += -(n * np.log2(n / n.sum())).sum()
for name, (raw, comp, hbits) in res.items():
    print(f"{name:18s} ratio {raw / comp:.2f}; high-byte stream entropy {hbits / (raw / 2):.2f} bits/sample")
