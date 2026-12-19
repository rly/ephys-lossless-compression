"""pcodec knobs on one segment: Conv1 delta per channel, compression level, page length; and the entropy-coding
overhead of pcodec on the LPC16 + causal common-mode residuals."""
import sys
from pathlib import Path

import numpy as np
import pcodec

sys.path.insert(0, str(Path(__file__).parent))
import npxcodec_lib as nl  # noqa: E402

x_all = np.load(sys.argv[1])
CHUNK = 30_000
chunks = [np.ascontiguousarray(x_all[i:i + CHUNK]) for i in range(0, x_all.shape[0], CHUNK)][:4]
raw = sum(c.nbytes for c in chunks)


def cfg(level, delta, page):
    return pcodec.ChunkConfig(compression_level=level, delta_spec=delta,
                              paging_spec=pcodec.PagingSpec.equal_pages_up_to(page))


def per_channel(arr_cm, config, dtype):
    n = 0
    for ch in arr_cm:
        b = pcodec.standalone.simple_compress(np.ascontiguousarray(ch.astype(dtype)), config)
        assert np.array_equal(pcodec.standalone.simple_decompress(b), ch.astype(dtype))
        n += len(b)
    return n


def h0(e):
    t = 0.0
    for c in range(e.shape[1]):
        _, n = np.unique(e[:, c], return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t


rows = []
for level in (8, 12):
    rows.append((f"x, auto delta, level {level}", sum(per_channel(c.T, cfg(level, pcodec.DeltaSpec.auto(), CHUNK), np.int16) for c in chunks)))
for order in (2, 4, 8, 16):
    for dt in (np.int16, np.int32):
        rows.append((f"x, conv1 order {order}, level 8, {np.dtype(dt).name}",
                     sum(per_channel(c.T, cfg(8, pcodec.DeltaSpec.try_conv1(order), CHUNK), dt) for c in chunks)))
es = [nl.residual_e(c, 16, True) for c in chunks]
side = sum(nl.side_bytes(c, 16) for c in chunks)
ent = sum(h0(e) for e in es) / 8
rows.append(("LPC16+CM e: order-0 entropy (+ side info)", ent + side))
for level in (8, 10, 12):
    for page in (CHUNK, 15000, 7500):
        rows.append((f"LPC16+CM e, no delta, level {level}, page {page}",
                     side + sum(per_channel(e.T, cfg(level, pcodec.DeltaSpec.no_op(), page), np.int32) for e in es)))
for name, n in rows:
    print(f"{name:48s} ratio {raw / n:.4f}  {n * 8 / (raw / 2):.4f} bits/sample", flush=True)
