"""pcodec level 8 vs 12 on 1 s x 384 chunks, channel-major and time-major, single thread, lossless check."""
import sys
import time
from pathlib import Path

import numpy as np
from numcodecs.pcodec import PCodec

CHUNK = 30_000
segs = sorted(Path(sys.argv[1]).glob("*.npy"))
for level in (8, 12):
    for layout in ("channel-major", "time-major"):
        pc = PCodec(level=level)
        raw = comp = enc = dec = 0
        for seg in segs:
            x = np.load(seg)
            for i in range(0, x.shape[0], CHUNK):
                c = x[i:i + CHUNK]
                a = np.ascontiguousarray(c.T) if layout == "channel-major" else np.ascontiguousarray(c)
                t0 = time.perf_counter(); b = pc.encode(a); t1 = time.perf_counter()
                y = np.frombuffer(pc.decode(b), dtype=np.int16); t2 = time.perf_counter()
                assert np.array_equal(y, a.ravel())
                raw += a.nbytes; comp += len(b); enc += t1 - t0; dec += t2 - t1
        print(f"pcodec {level:2d} {layout:14s} ratio {raw / comp:.3f} enc {raw / enc / 1e6:5.0f} MB/s dec {raw / dec / 1e6:5.0f} MB/s", flush=True)
