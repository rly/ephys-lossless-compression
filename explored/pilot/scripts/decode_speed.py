"""Decode-path timing, single thread, per 1 s x 384 chunk, best of 3 repeats per chunk."""
import ctypes
import sys
import time
from pathlib import Path

import blosc2

blosc2.set_nthreads(1)
import numpy as np
from numcodecs.pcodec import PCodec

SEGS, LIB = Path(sys.argv[1]), sys.argv[2]
lib = ctypes.CDLL(LIB)
for f in (lib.inv_delta_zigzag, lib.transpose16):
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
CHUNK = 30_000
pc = PCodec(level=8)
cp = dict(codec=blosc2.Codec.ZSTD, clevel=1, filters=[blosc2.Filter.SHUFFLE], typesize=2, nthreads=1)


def best(fn, n=3):
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); r = fn(); t.append(time.perf_counter() - t0)
    return min(t), r


tot = {}
raw = 0
for seg in sorted(SEGS.glob("*.npy"))[::2]:
    x = np.load(seg)
    for i in range(0, x.shape[0], CHUNK):
        c = np.ascontiguousarray(x[i:i + CHUNK])
        nt, nch = c.shape
        cm = np.ascontiguousarray(c.T)
        e = np.diff(cm, axis=1, prepend=np.int16(0))
        u = np.ascontiguousarray(((e << 1) ^ (e >> 15)).view(np.uint16))
        b2 = blosc2.compress2(u, **cp)
        pbuf = pc.encode(cm)
        out = np.empty_like(c)
        tmp = np.empty((nch, nt), dtype=np.int16)
        t, r = best(lambda: pc.decode(pbuf)); tot["pcodec decode (channel-major out)"] = tot.get("pcodec decode (channel-major out)", 0) + t
        dec_cm = np.frombuffer(r, dtype=np.int16).reshape(nch, nt)
        t, _ = best(lambda: lib.transpose16(dec_cm.ctypes.data, out.ctypes.data, nt, nch)); tot["C transpose to time-major"] = tot.get("C transpose to time-major", 0) + t
        assert np.array_equal(out, c)
        t, r = best(lambda: blosc2.decompress2(b2)); tot["blosc2 zstd1+unshuffle decompress"] = tot.get("blosc2 zstd1+unshuffle decompress", 0) + t
        uu = np.frombuffer(r, dtype=np.uint16)
        t, _ = best(lambda: lib.inv_delta_zigzag(uu.ctypes.data, out.ctypes.data, nt, nch)); tot["C un-zigzag + prefix sum + transpose"] = tot.get("C un-zigzag + prefix sum + transpose", 0) + t
        assert np.array_equal(out, c)
        raw += c.nbytes
for k, v in tot.items():
    print(f"{k:40s} {raw / v / 1e6:7.0f} MB/s")
p = raw / (tot["pcodec decode (channel-major out)"] + tot["C transpose to time-major"]) / 1e6
b = raw / (tot["blosc2 zstd1+unshuffle decompress"] + tot["C un-zigzag + prefix sum + transpose"]) / 1e6
print(f"\nend to end, time-major output: pcodec {p:.0f} MB/s, delta+zigzag+shuffle+zstd1 {b:.0f} MB/s")
