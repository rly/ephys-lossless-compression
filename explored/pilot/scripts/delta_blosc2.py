"""Per-channel time delta + zigzag (as uint16), channel-major chunk, then Blosc2 with various filters/codecs."""
import sys
import time
from pathlib import Path

import blosc2

blosc2.set_nthreads(1)
import numpy as np

SEGS = Path(sys.argv[1])
CHUNK = 30_000
F, C = blosc2.Filter, blosc2.Codec
CONFIGS = {
    "shuffle zstd1": ([F.SHUFFLE], C.ZSTD, 1),
    "shuffle zstd6": ([F.SHUFFLE], C.ZSTD, 6),
    "bitshuffle zstd1": ([F.BITSHUFFLE], C.ZSTD, 1),
    "bitshuffle zstd6": ([F.BITSHUFFLE], C.ZSTD, 6),
    "shuffle lz4hc5": ([F.SHUFFLE], C.LZ4HC, 5),
}


def fwd(c):
    e = np.diff(c.astype(np.int16), axis=0, prepend=np.int16(0))  # 10-bit input: diffs fit in int16
    u = ((e << 1) ^ (e >> 15)).view(np.uint16)
    return np.ascontiguousarray(u.T)


def inv(u, shape):
    u = u.reshape(shape[::-1]).T
    e = (u >> 1).astype(np.int16) ^ -(u & 1).astype(np.int16)
    return np.cumsum(e, axis=0, dtype=np.int16)


segs = sorted(SEGS.glob("*.npy"))
for name, (filters, codec, level) in CONFIGS.items():
    cp = dict(codec=codec, clevel=level, filters=filters, typesize=2, nthreads=1)
    raw = comp = enc = dec = 0
    for seg in segs:
        x = np.load(seg)
        for i in range(0, x.shape[0], CHUNK):
            c = x[i:i + CHUNK]
            t0 = time.perf_counter()
            buf = blosc2.compress2(fwd(c), **cp)
            t1 = time.perf_counter()
            y = inv(np.frombuffer(blosc2.decompress2(buf), dtype=np.uint16), c.shape)
            t2 = time.perf_counter()
            assert np.array_equal(y, c)
            raw += c.nbytes; comp += len(buf); enc += t1 - t0; dec += t2 - t1
    print(f"delta+zigzag, {name:18s} ratio {raw / comp:.2f} enc {raw / enc / 1e6:5.0f} MB/s dec {raw / dec / 1e6:5.0f} MB/s", flush=True)
