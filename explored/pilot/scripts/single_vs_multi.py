"""On all chunks: size of muxpred's single-channel path (per-channel LPC16 + range coder, side info counted) against
the full codec, to separate the cross-channel gain. Usage: single_vs_multi.py SEGS_DIR"""
import sys
from pathlib import Path

import numpy as np
import pcodec

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as v2  # noqa: E402
import npxcodec3 as v3  # noqa: E402

raw = s1 = full = 0
for seg in sorted(Path(sys.argv[1]).glob("*.npy")):
    x = np.load(seg)
    for i in range(x.shape[0] // 30000):
        c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
        T, C = c.shape
        coef = v3.fit_lpc(c, 16)
        r = np.empty((T, C), np.int64); m = np.empty((T, C), np.int64)
        v2.pred.npx_residuals(c.ctypes.data, T, C, coef.ctypes.data, 16, v2.Q, v2.SLOT_CHANS.ctypes.data,
                              v2.SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
        e = np.ascontiguousarray(r.T)
        sig_q = np.clip(np.round(1.4826 * np.median(np.abs(e), axis=1) * 8), 1, 255).astype(np.int64)
        init = v2.gauss_init(sig_q)
        out = np.empty(e.size * 5 + 4096, np.uint8); lens = np.empty(C, np.int64)
        n = v3.rc.rc_encode(e.ctypes.data, C, T, 1, init.ctypes.data, v2.INC, out.ctypes.data, out.size,
                            lens.ctypes.data)
        side = pcodec.standalone.simple_compress(np.concatenate([coef.ravel(), sig_q, lens]).astype(np.int32),
                                                 pcodec.ChunkConfig())
        raw += c.nbytes; s1 += n + len(side) + 12; full += len(v3.encode(c))
print(f"single-channel path {raw / s1:.4f}  full muxpred {raw / full:.4f}  cross-channel gain {s1 / full - 1:+.2%}")
