"""Time each step of npxcodec3.decode on one chunk."""
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pcodec

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as v2  # noqa: E402
import npxcodec3 as v3  # noqa: E402

x = np.load(sys.argv[1], mmap_mode="r")
c = np.ascontiguousarray(x[:30000])
buf = v3.encode(c)
for nt in (1, 4):
    ts = {}
    for rep in range(3):
        t0 = time.perf_counter()
        T, C, order, rows, lags, nctx, nside = struct.unpack_from(v3.HDR, buf, 0)
        h = struct.calcsize(v3.HDR)
        side = pcodec.standalone.simple_decompress(buf[h:h + nside]).astype(np.int64)
        ntap, tk, tdb, tl, J, dest, toff, tch = v3.block_taps(rows, lags)
        i = 0
        coef = side[i:i + C * order].reshape(C, order); i += C * order
        wm = side[i:i + C]; i += C
        tw = side[i:i + len(tch)]; i += len(tch)
        sig_q = side[i:i + C]; i += C
        lens = np.ascontiguousarray(side[i:i + C])
        init = v2.gauss_init(sig_q)
        t1 = time.perf_counter()
        body = np.frombuffer(buf, np.uint8, offset=h + nside)
        e_cm = np.empty((C, T), np.int32)
        v3.rc.rc_decode_fast(body.ctypes.data, lens.ctypes.data, C, T, init.ctypes.data, v3.INC, e_cm.ctypes.data, nt)
        t2 = time.perf_counter()
        eb = np.ascontiguousarray(e_cm.reshape(16, 24, T).transpose(2, 1, 0))
        coefb = np.ascontiguousarray(coef.reshape(16, 24, order).transpose(1, 2, 0)).astype(np.int32)
        wmb = v3.to_block(wm).astype(np.int32)
        twb = np.zeros(24 * J * 16, np.int32); twb[dest] = tw
        xb = np.empty((T, 24, 16), np.int16)
        t3 = time.perf_counter()
        v3.fast.npx_decode3(eb.ctypes.data, T, coefb.ctypes.data, order, v3.Q, wmb.ctypes.data, ntap.ctypes.data,
                            tk.ctypes.data, tdb.ctypes.data, tl.ctypes.data, twb.ctypes.data, J, v3.Q2, xb.ctypes.data)
        t4 = time.perf_counter()
        y = np.ascontiguousarray(xb.transpose(0, 2, 1)).reshape(T, C)
        t5 = time.perf_counter()
        assert np.array_equal(y, c)
        for k, v in (("side + tables", t1 - t0), ("range decode", t2 - t1), ("layout in", t3 - t2),
                     ("prediction", t4 - t3), ("layout out", t5 - t4)):
            ts[k] = min(ts.get(k, 1e9), v)
    print(f"threads {nt}: " + ", ".join(f"{k} {v * 1e3:.0f} ms" for k, v in ts.items()))
