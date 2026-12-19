"""Entropy gain from already-decoded spatial neighbors (one row down: c-2 same column, c-1 other column, both in
the previous ADC slot) on top of LPC16 + gain * previous-slot mean. Joint per-channel least squares; every
regressor is available to a decoder at the time channel c is reconstructed."""
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec_lib as nl  # noqa: E402


def h0(e):
    t = 0.0
    for c in range(e.shape[1]):
        _, n = np.unique(e[:, c], return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t / e.size


def regress(r, feats, q=6):
    """r[:, c] minus the rounded least-squares combination of feats[k][:, c], coefficients quantized to 1/2^q."""
    out = np.empty_like(r)
    for c in range(r.shape[1]):
        F = np.stack([f[:, c] for f in feats], axis=1).astype(np.float64)
        w = np.linalg.lstsq(F, r[:, c].astype(np.float64), rcond=None)[0]
        wi = np.round(w * (1 << q)).astype(np.int64)
        out[:, c] = r[:, c] - ((np.stack([f[:, c] for f in feats], axis=1) @ wi + (1 << (q - 1))) >> q)
    return out


acc = {}
for seg in sorted(Path(sys.argv[1]).glob("*.npy"))[::3]:
    x = np.load(seg)
    for i in (0, 5):
        c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
        T, C = c.shape
        coef = nl.fit_lpc(c, 16)
        r = np.empty((T, C), dtype=np.int64)
        m = np.empty((T, C), dtype=np.int64)
        nl.lib.npx_residuals(c.ctypes.data, T, C, coef.ctypes.data, 16, nl.Q, nl.SLOT_CHANS.ctypes.data,
                             nl.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
        # neighbors one row down, only where they sit in the previous slot (within the same 24-channel block)
        idx = np.arange(C)
        down_same = np.zeros_like(r)
        down_other = np.zeros_like(r)
        ok = (idx % 24) >= 2
        down_same[:, ok] = r[:, idx[ok] - 2]
        other = np.where(idx % 2 == 0, idx - 1, idx - 3)
        ok2 = ((idx % 24) >= 2) & (other >= 0) & (nl.slot[np.clip(other, 0, C - 1)] == (nl.slot - 1))
        down_other[:, ok2] = r[:, other[ok2]]
        cases = {
            "gain*mean(prev slot)": regress(r, [m]),
            "+ c-2 (same column, row below)": regress(r, [m, down_same]),
            "+ c-2 and other column row below": regress(r, [m, down_same, down_other]),
        }
        for k, e in cases.items():
            acc.setdefault(k, []).append(h0(e))
    print(seg.stem, flush=True)
for k, v in acc.items():
    print(f"{k:36s} {np.mean(v):.4f} bits")
