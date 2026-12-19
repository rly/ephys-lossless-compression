"""Time each step of npxcodec2 encode and decode on two chunks."""
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pcodec

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as cdc  # noqa: E402

x = np.load(sys.argv[1])
T_ = {}


def tic(k, t0):
    T_[k] = T_.get(k, 0) + time.perf_counter() - t0
    return time.perf_counter()


for i in range(2):
    c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
    T, C = c.shape
    t = time.perf_counter()
    coef = cdc.fit_lpc(c, 16); t = tic("enc: fit LPC (lstsq)", t)
    r = np.empty((T, C), dtype=np.int64); m = np.empty((T, C), dtype=np.int64)
    cdc.pred.npx_residuals(c.ctypes.data, T, C, coef.ctypes.data, 16, cdc.Q, cdc.SLOT_CHANS.ctypes.data,
                           cdc.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data); t = tic("enc: LPC residual + slot mean (C)", t)
    toff, tch, tlag = cdc.taps(2, 3); t = tic("enc: tap layout", t)
    e = np.empty_like(r)
    for ch in range(C):
        js = range(toff[ch], toff[ch + 1])
        F = np.stack([m[:, ch]] + [cdc.lagged(r[:, tch[j]], tlag[j]) for j in js], axis=1)
        w = np.linalg.lstsq(F.astype(np.float64), r[:, ch].astype(np.float64), rcond=None)[0]
        wi = np.round(w * (1 << cdc.Q2)).astype(np.int64)
        e[:, ch] = r[:, ch] - ((F @ wi + (1 << (cdc.Q2 - 1))) >> cdc.Q2)
    t = tic("enc: stage-2 fit + residual (numpy)", t)
    b = cdc.encode(c, 16, 2, 3, 1)
    t = time.perf_counter()
    # decode pieces
    Tt, Cc, order, rows, lags, nctx, nside = struct.unpack_from("<IHBBBBI", b, 0)
    h = struct.calcsize("<IHBBBBI")
    side = pcodec.standalone.simple_decompress(b[h:h + nside]).astype(np.int64); t = tic("dec: side info", t)
    j = 0
    coef = np.ascontiguousarray(side[j:j + C * 16].reshape(C, 16)); j += C * 16
    wm = np.ascontiguousarray(side[j:j + C]); j += C
    tw = np.ascontiguousarray(side[j:j + len(tch)]); j += len(tch)
    sig_q = side[j:j + C]; j += C
    lens = np.ascontiguousarray(side[j:j + C])
    init = cdc.gauss_init(sig_q); t = tic("dec: initial tables", t)
    body = np.frombuffer(b[h + nside:], dtype=np.uint8)
    e_cm = np.empty((C, T), dtype=np.int64)
    cdc.rc.rc_decode(body.ctypes.data, lens.ctypes.data, C, T, 1, init.ctypes.data, cdc.INC, e_cm.ctypes.data); t = tic("dec: range decode (C)", t)
    e2 = np.ascontiguousarray(e_cm.T); t = tic("dec: transpose", t)
    xo = np.empty((T, C), dtype=np.int16); rr = np.empty((T, C), dtype=np.int64)
    cdc.pred.npx_decode2(e2.ctypes.data, T, C, coef.ctypes.data, 16, cdc.Q, wm.ctypes.data, toff.ctypes.data,
                         tch.ctypes.data, tlag.ctypes.data, tw.ctypes.data, cdc.Q2, cdc.SLOT_CHANS.ctypes.data,
                         cdc.SLOT_N.ctypes.data, 12, xo.ctypes.data, rr.ctypes.data); t = tic("dec: prediction loop (C)", t)
    assert np.array_equal(xo, c)
mb = 2 * 30000 * 384 * 2 / 1e6
for k, v in T_.items():
    print(f"{k:40s} {v / 2:6.3f} s per chunk  ({mb / v:7.1f} MB/s)")
