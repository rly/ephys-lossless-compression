"""Cross-check npxcodec3 against npxcodec2 on two chunks: sizes, exact round trips both ways, and step timings."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec2 as v2  # noqa: E402
import npxcodec3 as v3  # noqa: E402

x = np.load(sys.argv[1], mmap_mode="r")
for i in range(2):
    c = np.ascontiguousarray(x[i * 30000:(i + 1) * 30000])
    t = time.perf_counter(); coef3 = v3.fit_lpc(c, 16); t1 = time.perf_counter() - t
    t = time.perf_counter(); coef2 = v2.fit_lpc(c, 16); t2 = time.perf_counter() - t
    print(f"LPC fit {t1:.3f} s (v2 {t2:.3f} s), coefficients differing: {np.sum(coef2 != coef3)} of {coef2.size}, "
          f"max diff {np.abs(coef2 - coef3).max()}")
    t = time.perf_counter(); b3 = v3.encode(c); te3 = time.perf_counter() - t
    t = time.perf_counter(); b2 = v2.encode(c); te2 = time.perf_counter() - t
    for nt in (1, 4, 8):
        t = time.perf_counter(); y = v3.decode(b3, nt); td = time.perf_counter() - t
        assert np.array_equal(y, c)
        print(f"  v3 decode, {nt} threads: {td:.3f} s")
    assert np.array_equal(v3.decode(b2), c) and np.array_equal(v2.decode(b3), c)
    t = time.perf_counter(); v2.decode(b2); td2 = time.perf_counter() - t
    print(f"chunk {i}: bytes v3 {len(b3)} v2 {len(b2)} ({len(b3) / len(b2) - 1:+.4%}); encode v3 {te3:.2f} s "
          f"v2 {te2:.2f} s; decode v2 {td2:.3f} s; cross decodes exact")
