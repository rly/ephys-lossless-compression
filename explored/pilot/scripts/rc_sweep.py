"""Round trip and size of the adaptive range coder on LPC16 + causal common-mode residuals."""
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec_lib as nl  # noqa: E402

rc = ctypes.CDLL(str(Path(__file__).resolve().parent.parent / "c" / "librc.dylib"))
P_ = ctypes.c_void_p
rc.rc_encode.restype = ctypes.c_int64
rc.rc_encode.argtypes = [P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, ctypes.c_uint32, P_, ctypes.c_int64, P_]
rc.rc_decode.argtypes = [P_, P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, ctypes.c_uint32, P_]
K = 192


def gauss_init(e_cm, weight):
    """Per-channel initial counts: a discretized Gaussian over zigzag symbols, with the channel's robust width
    quantized to 1/8 (one stored byte per channel), scaled to total `weight` (0 means flat)."""
    C = e_cm.shape[0]
    if weight == 0:
        return np.ones((C, K), dtype=np.uint32), 0
    mad = 1.4826 * np.median(np.abs(e_cm), axis=1)
    sig = np.clip(np.round(mad * 8), 1, 255) / 8
    u = np.arange(K - 1)
    val = np.where(u % 2 == 0, u // 2, -(u + 1) // 2)
    p = np.exp(-0.5 * (val[None, :] / sig[:, None]) ** 2)
    p = np.concatenate([p, np.full((C, 1), 1e-4)], axis=1)
    p /= p.sum(1, keepdims=True)
    return np.maximum(1, np.round(p * weight)).astype(np.uint32), C


def rc_roundtrip(e_cm, nctx, weight=0, inc=32):
    C, T = e_cm.shape
    init, extra = gauss_init(e_cm, weight)
    out = np.empty(e_cm.size * 4 + 1024, dtype=np.uint8)
    lens = np.empty(C, dtype=np.int64)
    n = rc.rc_encode(e_cm.ctypes.data, C, T, nctx, init.ctypes.data, inc, out.ctypes.data, out.size, lens.ctypes.data)
    assert n > 0
    back = np.empty_like(e_cm)
    rc.rc_decode(out.ctypes.data, lens.ctypes.data, C, T, nctx, init.ctypes.data, inc, back.ctypes.data)
    assert np.array_equal(back, e_cm)
    return n + 4 * C + extra  # stream lengths and one width byte per channel


def h0(e):
    t = 0.0
    for c in range(e.shape[1]):
        _, n = np.unique(e[:, c], return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t / 8


x_all = np.load(sys.argv[1])
chunks = [np.ascontiguousarray(x_all[i:i + 30000]) for i in range(0, x_all.shape[0], 30000)][:4]
raw = sum(c.nbytes for c in chunks)
side = sum(nl.side_bytes(c, 16) for c in chunks)
es = [np.ascontiguousarray(nl.residual_e(c, 16, True).T) for c in chunks]
res = {"order-0 entropy": side + sum(h0(e.T) for e in es)}
for weight in (0, 2000, 8000, 30000):
    for inc in (4, 8, 16, 32):
        res[f"range coder, prior {weight}, inc {inc}"] = side + sum(rc_roundtrip(e, 1, weight, inc) for e in es)
for k, n in res.items():
    print(f"{k:32s} ratio {raw / n:.4f}  {n * 8 / (raw / 2):.4f} bits/sample")
