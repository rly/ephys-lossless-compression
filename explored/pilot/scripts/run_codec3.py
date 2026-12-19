"""Measure npxcodec3 over all chunks of the given segments: exact round trip (1 and 4 decoder threads), all bytes
counted, and npxcodec2's decoder on every stream. Usage: run_codec3.py SEGS_DIR"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as v2  # noqa: E402
import npxcodec3 as v3  # noqa: E402

raw = comp = te = td1 = td4 = 0
per = {}
for seg in sorted(Path(sys.argv[1]).glob("*.npy")):
    x = np.load(seg)
    for i in range(x.shape[0] // 30000):
        c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
        t0 = time.perf_counter(); b = v3.encode(c); t1 = time.perf_counter()
        y1 = v3.decode(b, 1); t2 = time.perf_counter()
        y4 = v3.decode(b, 4); t3 = time.perf_counter()
        assert np.array_equal(y1, c) and np.array_equal(y4, c) and np.array_equal(v2.decode(b), c), seg.stem
        raw += c.nbytes; comp += len(b); te += t1 - t0; td1 += t2 - t1; td4 += t3 - t2
        s = seg.stem.split("_")[0]
        per[s] = (per.get(s, (0, 0))[0] + c.nbytes, per.get(s, (0, 0))[1] + len(b))
sess = "  ".join(f"{k} {v[0] / v[1]:.3f}" for k, v in per.items())
print(f"chunks {raw // (30000 * 384 * 2)}: ratio {raw / comp:.4f} ({comp * 8 / (raw / 2):.4f} bits) [{sess}]  "
      f"enc {raw / te / 1e6:.1f} MB/s  dec 1 thread {raw / td1 / 1e6:.1f} MB/s  dec 4 threads {raw / td4 / 1e6:.1f} MB/s")
