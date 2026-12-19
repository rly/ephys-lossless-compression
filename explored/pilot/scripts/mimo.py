"""Stage-2 multichannel prediction of LPC residuals: for channel c, least squares on residuals of channels within
`rows` rows (c-2*rows .. c+2*rows, same 24-channel block) at lags 0 (only if decoded earlier at that sample) up to
`lags`, the channel's own residual at lags 1..lags, and the previous-slot mean. Weights in Q8. Reports entropy plus
the cost of the weights (each nonzero-capable weight counted at 10 bits)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec_lib as nl  # noqa: E402

C = 384
pos = np.empty(C, dtype=int)
pos[nl.SLOT_CHANS] = np.arange(C)


def h0(e):
    t = 0.0
    for c in range(e.shape[1]):
        _, n = np.unique(e[:, c], return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t / e.size


def features(r, m, c, rows, lags):
    fs = [m[:, c]]
    for off in range(-2 * rows, 2 * rows + 1):
        nb = c + off
        if nb < 0 or nb >= C or nb // 24 != c // 24:
            continue
        for lag in range(0, lags + 1):
            if off == 0 and lag == 0:
                continue
            if lag == 0 and pos[nb] > pos[c]:
                continue
            f = np.zeros(len(r), dtype=np.int64)
            f[lag:] = r[:len(r) - lag, nb] if lag else r[:, nb]
            fs.append(f)
    return np.stack(fs, axis=1)


def stage2(r, m, rows, lags, q=8):
    e = np.empty_like(r)
    nw = 0
    for c in range(C):
        F = features(r, m, c, rows, lags)
        w = np.linalg.lstsq(F.astype(np.float64), r[:, c].astype(np.float64), rcond=None)[0]
        wi = np.round(w * (1 << q)).astype(np.int64)
        e[:, c] = r[:, c] - ((F @ wi + (1 << (q - 1))) >> q)
        nw += len(wi)
    return e, nw


acc = {}
configs = [(1, 4), (1, 6), (2, 4), (2, 6), (2, 8), (2, 12)]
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
        for rows, lags in configs:
            e, nw = stage2(r, m, rows, lags)
            acc.setdefault((rows, lags), []).append((h0(e), nw * 10 / e.size))
    print(seg.stem, flush=True)
for (rows, lags), v in acc.items():
    v = np.array(v)
    print(f"rows ±{rows}, lags 0..{lags}: entropy {v[:, 0].mean():.4f} + weights {v[:, 1].mean():.4f} = {v.sum(1).mean():.4f} bits")
