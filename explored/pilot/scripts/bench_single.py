"""muxpred's single-channel path (integer LPC + adaptive range coder with a Gaussian start table) on 1-D int16
arrays, with an exact round trip and all bytes counted, plus pcodec for reference. Usage: bench_single.py FILE..."""
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pcodec

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as v2  # noqa: E402
import npxcodec3 as v3  # noqa: E402

P_ = v2.P_
v2.pred.npx_decode.argtypes = [P_, v2.ctypes.c_int64, v2.ctypes.c_int32, P_, v2.ctypes.c_int32, v2.ctypes.c_int32, P_,
                               v2.ctypes.c_int32, P_, P_, v2.ctypes.c_int32, P_, P_]
ONE = np.zeros(1, np.int32)
N1 = np.ones(1, np.int32)
G0 = np.zeros(1, np.int64)


def enc(x, P):
    T = len(x)
    xc = np.ascontiguousarray(x.reshape(T, 1))
    coef = v3.fit_lpc(xc, P)
    r = np.empty((T, 1), np.int64); m = np.empty((T, 1), np.int64)
    v2.pred.npx_residuals(xc.ctypes.data, T, 1, coef.ctypes.data, P, v2.Q, ONE.ctypes.data, N1.ctypes.data, 1,
                          r.ctypes.data, m.ctypes.data)
    e = np.ascontiguousarray(r.T)
    sig_q = np.clip(np.round(1.4826 * np.median(np.abs(e), axis=1) * 8), 1, 255).astype(np.int64)
    init = v2.gauss_init(sig_q)
    out = np.empty(T * 5 + 4096, np.uint8); lens = np.empty(1, np.int64)
    n = v3.rc.rc_encode(e.ctypes.data, 1, T, 1, init.ctypes.data, v2.INC, out.ctypes.data, out.size, lens.ctypes.data)
    side = coef.astype(np.int16).tobytes() + bytes([int(sig_q[0])])
    return struct.pack("<IB", T, P) + side + out[:n].tobytes()


def dec(b):
    T, P = struct.unpack_from("<IB", b, 0)
    coef = np.frombuffer(b, np.int16, P, 5).astype(np.int64).reshape(1, P)
    sig_q = np.array([b[5 + 2 * P]], np.int64)
    init = v2.gauss_init(sig_q)
    body = np.frombuffer(b, np.uint8, offset=6 + 2 * P)
    lens = np.array([len(body)], np.int64)
    e = np.empty((1, T), np.int32)
    v3.rc.rc_decode_fast(body.ctypes.data, lens.ctypes.data, 1, T, init.ctypes.data, v2.INC, e.ctypes.data, 1)
    e = e.astype(np.int64).reshape(T, 1)
    x = np.empty((T, 1), np.int16); r = np.empty((T, 1), np.int64)
    v2.pred.npx_decode(e.ctypes.data, T, 1, coef.ctypes.data, P, v2.Q, G0.ctypes.data, 6, ONE.ctypes.data,
                       N1.ctypes.data, 1, x.ctypes.data, r.ctypes.data)
    return x.ravel()


def run(name, f, x):
    t0 = time.perf_counter(); b = f[0](x); t1 = time.perf_counter(); y = f[1](b); t2 = time.perf_counter()
    assert np.array_equal(y, x)
    return f"{name} {x.nbytes / len(b):.3f} (enc {x.nbytes / (t1 - t0) / 1e6:.0f}, dec {x.nbytes / (t2 - t1) / 1e6:.0f} MB/s)"


for fn in sys.argv[1:]:
    x = np.load(fn, allow_pickle=False)
    assert x.dtype == np.int16 and x.ndim == 1
    d = np.diff(np.unique(x))
    print(f"{Path(fn).stem}: n={len(x)}, robust sd {1.4826 * np.median(np.abs(x - np.median(x))):.1f}, "
          f"value step gcd {np.gcd.reduce(d)}")
    res = []
    for P in (6, 16, 32):
        res.append(run(f"lpc{P}+rc", (lambda a, P=P: enc(a, P), dec), x))
    cfg = pcodec.ChunkConfig()
    res.append(run("pcodec", (lambda a: pcodec.standalone.simple_compress(a, cfg),
                              pcodec.standalone.simple_decompress), x))
    print("   " + "; ".join(res))
