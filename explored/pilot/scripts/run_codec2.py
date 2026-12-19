"""Measure npxcodec2 (exact round trip, all bytes counted) for given settings over segments.
Usage: run_codec2.py SEGS_DIR MAX_CHUNKS_PER_SEG ORDER,ROWS,LAGS,NCTX [...]"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as cdc  # noqa: E402

segs = sorted(Path(sys.argv[1]).glob("*.npy"))
nmax = int(sys.argv[2])
for spec in sys.argv[3:]:
    order, rows, lags, nctx = map(int, spec.split(","))
    raw = comp = te = td = 0
    per = {}
    for seg in segs:
        x = np.load(seg)
        for i in range(min(nmax, x.shape[0] // 30000)):
            c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
            t0 = time.perf_counter(); b = cdc.encode(c, order, rows, lags, nctx); t1 = time.perf_counter()
            y = cdc.decode(b); t2 = time.perf_counter()
            assert np.array_equal(y, c), f"mismatch {seg.stem} {i}"
            raw += c.nbytes; comp += len(b); te += t1 - t0; td += t2 - t1
            s = seg.stem.split("_")[0]
            per[s] = (per.get(s, (0, 0))[0] + c.nbytes, per.get(s, (0, 0))[1] + len(b))
    sess = "  ".join(f"{k} {v[0] / v[1]:.3f}" for k, v in per.items())
    print(f"order {order} rows ±{rows} lags 0..{lags} ctx {nctx}: ratio {raw / comp:.4f} "
          f"({comp * 8 / (raw / 2):.4f} bits)  [{sess}]  enc {raw / te / 1e6:.1f} MB/s dec {raw / td / 1e6:.1f} MB/s",
          flush=True)
