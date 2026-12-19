"""pcodec references on the same 120 chunks: numcodecs PCodec on the channel-major chunk (as in the first
benchmark), and stock pcodec with Conv1 order 4 and one standalone pcodec chunk per channel."""
import sys
import time
from pathlib import Path

import numpy as np
import pcodec
from numcodecs.pcodec import PCodec

segs = sorted(Path(sys.argv[1]).glob("*.npy"))
conv = pcodec.ChunkConfig(delta_spec=pcodec.DeltaSpec.try_conv1(4))
res = {"pcodec 8, channel-major (numcodecs)": [0, 0, 0, 0], "pcodec Conv1 order 4, one chunk per channel": [0, 0, 0, 0]}
for seg in segs:
    x = np.load(seg)
    for i in range(0, x.shape[0], 30000):
        cm = np.ascontiguousarray(x[i:i + 30000].T)
        t0 = time.perf_counter(); b = PCodec(level=8).encode(cm); t1 = time.perf_counter()
        y = np.frombuffer(PCodec(level=8).decode(b), dtype=np.int16).reshape(cm.shape); t2 = time.perf_counter()
        assert np.array_equal(y, cm)
        r = res["pcodec 8, channel-major (numcodecs)"]; r[0] += cm.nbytes; r[1] += len(b); r[2] += t1 - t0; r[3] += t2 - t1
        t0 = time.perf_counter(); bs = [pcodec.standalone.simple_compress(row, conv) for row in cm]; t1 = time.perf_counter()
        ys = [pcodec.standalone.simple_decompress(bb) for bb in bs]; t2 = time.perf_counter()
        assert all(np.array_equal(a, row) for a, row in zip(ys, cm))
        r = res["pcodec Conv1 order 4, one chunk per channel"]; r[0] += cm.nbytes; r[1] += sum(map(len, bs)); r[2] += t1 - t0; r[3] += t2 - t1
for k, (raw, comp, te, td) in res.items():
    print(f"{k:46s} ratio {raw / comp:.4f} ({comp * 8 / (raw / 2):.4f} bits)  enc {raw / te / 1e6:.0f} MB/s  dec {raw / td / 1e6:.0f} MB/s")
