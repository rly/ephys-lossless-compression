"""Entropy with richer causal spatial predictors. Decoding order at each sample: slot by slot, and within a slot by
ascending channel index. A neighbor at the same sample is usable only if it comes earlier in that order."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec_lib as nl  # noqa: E402
from neighbors import h0, regress  # noqa: E402

C = 384
slot = nl.slot
pos = np.empty(C, dtype=int)  # position of each channel in the decoding order within a sample
pos[nl.SLOT_CHANS] = np.arange(C)


def feat(r, offset, lag):
    """r[t - lag, c + offset] where that value is decoded before (t, c) and in the same 24-channel block."""
    f = np.zeros_like(r)
    idx = np.arange(C)
    nb = idx + offset
    ok = (nb >= 0) & (nb < C) & (nb // 24 == idx // 24)
    if lag == 0:
        ok &= pos[np.clip(nb, 0, C - 1)] < pos[idx]
        f[:, ok] = r[:, nb[ok]]
    else:
        f[lag:, ok] = r[:-lag, nb[ok]]
    return f


acc = {}
for seg in sorted(Path(sys.argv[1]).glob("*.npy"))[::3]:
    x = np.load(seg)
    for i in (0, 5):
        c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
        T = c.shape[0]
        coef = nl.fit_lpc(c, 16)
        r = np.empty((T, C), dtype=np.int64)
        m = np.empty((T, C), dtype=np.int64)
        nl.lib.npx_residuals(c.ctypes.data, T, C, coef.ctypes.data, 16, nl.Q, nl.SLOT_CHANS.ctypes.data,
                             nl.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
        below1 = [feat(r, -1, 0), feat(r, -2, 0)]
        below2 = [feat(r, -3, 0), feat(r, -4, 0)]
        above_lag = [feat(r, 1, 1), feat(r, 2, 1)]
        below_lag = [feat(r, -1, 1), feat(r, -2, 1)]
        self_lag = [feat(r, 0, 1)]
        cases = {
            "mean(prev slot)": [m],
            "+ row below (c-1, c-2)": [m] + below1,
            "+ two rows below": [m] + below1 + below2,
            "+ row above at t-1": [m] + below1 + below2 + above_lag,
            "+ row below at t-1, own r at t-1": [m] + below1 + below2 + above_lag + below_lag + self_lag,
            "no slot mean, neighbors only": below1 + below2 + above_lag,
        }
        for k, fs in cases.items():
            acc.setdefault(k, []).append(h0(regress(r, fs)))
    print(seg.stem, flush=True)
for k, v in acc.items():
    print(f"{k:36s} {np.mean(v):.4f} bits")
