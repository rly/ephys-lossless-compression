"""Conditional entropy of residuals given a local-energy context, per channel per 1 s chunk."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from entropy import predictors, h0_per_channel  # noqa: E402

SEGS = Path(sys.argv[1])
CHUNK = 30_000


def h_ctx(e, ctx):
    total = 0.0
    for c in range(e.shape[1]):
        for k in np.unique(ctx[:, c]):
            v = e[ctx[:, c] == k, c]
            _, n = np.unique(v, return_counts=True)
            total += -(n * np.log2(n / n.sum())).sum()
    return total / e.size


def energy_ctx(e, n_ctx=8):
    a = np.abs(e)
    s = np.zeros_like(a)
    s[1:] += a[:-1]
    s[2:] += a[:-2]
    return np.minimum(np.floor(np.log2(s + 1)).astype(int), n_ctx - 1)


def spatial_ctx(e, n_ctx=8):
    # energy of the already-decoded neighbor channels (c-1, c-2) at the same sample, plus previous sample
    a = np.abs(e)
    s = np.zeros_like(a)
    s[:, 1:] += a[:, :-1]
    s[:, 2:] += a[:, :-2]
    s[1:] += a[:-1]
    return np.minimum(np.floor(np.log2(s + 1)).astype(int), n_ctx - 1)


res = {}
for seg in sorted(SEGS.glob("*.npy")):
    x = np.load(seg)
    for i in (0, 9):
        p = predictors(x[i * CHUNK:(i + 1) * CHUNK])
        for name in ("time diff (order 1)", "LPC 4 minus slot median"):
            e = p[name]
            res.setdefault((name, "order 0"), []).append(h0_per_channel(e))
            res.setdefault((name, "time-energy context"), []).append(h_ctx(e, energy_ctx(e)))
            res.setdefault((name, "time+channel-energy context"), []).append(h_ctx(e, spatial_ctx(e)))
for (name, kind), v in res.items():
    b = np.mean(v)
    print(f"{name:26s} {kind:28s} {b:5.2f} bits -> ratio bound {16 / b:4.2f}")
