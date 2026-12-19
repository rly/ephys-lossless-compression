"""Does a sign-sign LMS stage on the stage-2 residuals lower the order-0 entropy?"""
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as cdc  # noqa: E402

lib = ctypes.CDLL(str(Path(__file__).resolve().parent.parent / "c" / "liblms.dylib"))
P_ = ctypes.c_void_p
lib.lms_forward.argtypes = [P_, P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]


def h0(e_cm):
    t = 0.0
    for row in e_cm:
        _, n = np.unique(row, return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t / e_cm.size


def stage2_e(x):
    """Recompute the stage-2 residual the codec would entropy-code (mirrors npxcodec2.encode)."""
    T, C = x.shape
    coef = cdc.fit_lpc(x, 16)
    r = np.empty((T, C), dtype=np.int64)
    m = np.empty((T, C), dtype=np.int64)
    cdc.pred.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, 16, cdc.Q, cdc.SLOT_CHANS.ctypes.data,
                           cdc.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
    toff, tch, tlag = cdc.taps(2, 3)
    e = np.empty_like(r)
    for c in range(C):
        js = range(toff[c], toff[c + 1])
        F = np.stack([m[:, c]] + [cdc.lagged(r[:, tch[j]], tlag[j]) for j in js], axis=1)
        w = np.linalg.lstsq(F.astype(np.float64), r[:, c].astype(np.float64), rcond=None)[0]
        wi = np.round(w * (1 << cdc.Q2)).astype(np.int64)
        e[:, c] = r[:, c] - ((F @ wi + (1 << (cdc.Q2 - 1))) >> cdc.Q2)
    return np.ascontiguousarray(e.T)


x = np.load(sys.argv[1])
res = {}
for i in (0, 5):
    e = stage2_e(np.ascontiguousarray(x[i * 30000:(i + 1) * 30000]))
    C, T = e.shape
    res.setdefault("no LMS", []).append(h0(e))
    for n, sh, mu in [(8, 12, 1), (16, 12, 1), (16, 14, 4), (32, 14, 2), (32, 16, 8)]:
        out = np.empty_like(e)
        lib.lms_forward(e.ctypes.data, out.ctypes.data, C, T, n, sh, mu)
        res.setdefault(f"LMS n={n} shift={sh} mu={mu}", []).append(h0(out))
for k, v in res.items():
    print(f"{k:28s} {np.mean(v):.4f} bits")
