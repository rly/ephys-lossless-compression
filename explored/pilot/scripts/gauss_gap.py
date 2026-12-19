"""How much of the residual entropy is non-Gaussian (spikes, artifacts)? Upper bound on what any predictor
of spikes or other structure could still remove, relative to Gaussian noise of the same robust width."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from entropy import slot  # noqa: E402

CHUNK = 30_000


def lpc_residual(x, order):
    out = np.empty(x.shape, dtype=np.int32)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        coef = np.round(np.linalg.lstsq(X, s[order:], rcond=None)[0] * 4096) / 4096
        pred = np.zeros_like(s)
        pred[order:] = X @ coef
        out[:, c] = x[:, c] - np.round(pred).astype(np.int32)
    return out


def disc_gauss_entropy(sigma):
    k = np.arange(-int(12 * sigma) - 5, int(12 * sigma) + 6)
    p = np.exp(-0.5 * (k / sigma) ** 2)
    p /= p.sum()
    return -(p * np.log2(p)).sum()


rows = []
for seg in sorted(Path(sys.argv[1]).glob("*.npy"))[::3]:
    x = np.load(seg)
    for i in (0, 5, 9):
        c = x[i * CHUNK:(i + 1) * CHUNK].astype(np.int32)
        r = lpc_residual(c, 16)
        cm = np.zeros_like(r)
        for s in range(12):
            m = slot == s
            cm[:, m] = np.round(np.median(r[:, m], axis=1, keepdims=True)).astype(np.int32)
        r = r - cm
        for ch in range(r.shape[1]):
            e = r[:, ch]
            if e.std() == 0:
                continue
            _, n = np.unique(e, return_counts=True)
            h = -(n * np.log2(n / n.sum())).sum() / e.size
            mad = 1.4826 * np.median(np.abs(e - np.median(e)))
            big = np.abs(e) > 5 * mad
            rows.append((h, disc_gauss_entropy(mad), disc_gauss_entropy(e.std()), big.mean(), mad))
a = np.array(rows)
h, hg_mad, hg_std, frac, mad = a.mean(0)
print(f"actual residual entropy                   {h:.3f} bits/sample")
print(f"Gaussian, same robust width (MAD)        {hg_mad:.3f}   -> non-Gaussian excess {h - hg_mad:+.3f} bits ({(h - hg_mad) / h:.1%})")
print(f"Gaussian, same standard deviation        {hg_std:.3f}")
print(f"samples beyond 5 robust sigma            {frac:.2e}; median robust sigma {np.median(a[:, 4]):.1f} LSB")
print(f"ratio bound if all excess removed        {16 / hg_mad:.2f} (vs {16 / h:.2f})")
