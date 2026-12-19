"""Ratio of per-channel delta + zigzag in (2000, 384) blocks, stored time-major or transposed to channel-major within
each block, then byte shuffle + zstd1, with Blosc2's default (forward-compatible) and always-split modes.
Each block is compressed as its own Blosc2 block, as b2nd would."""
import sys
from pathlib import Path

import blosc2
import numpy as np

blosc2.set_nthreads(1)
B0 = 2000
res = {}
for seg in sorted(Path(sys.argv[1]).glob("*.npy")):
    x = np.load(seg)
    for i in range(0, x.shape[0], B0):
        blk = x[i:i + B0]
        e = np.diff(blk, axis=0, prepend=np.int16(0))  # first row kept, as deltazig does per block
        z = ((e << 1) ^ (e >> 15)).view(np.uint16)
        for layout, a in (("time-major", np.ascontiguousarray(z)), ("channel-major (transposed)", np.ascontiguousarray(z.T))):
            for split in ("forward-compat", "always"):
                sm = blosc2.SplitMode.FORWARD_COMPAT_SPLIT if split == "forward-compat" else blosc2.SplitMode.ALWAYS_SPLIT
                cp = dict(codec=blosc2.Codec.ZSTD, clevel=1, filters=[blosc2.Filter.SHUFFLE], typesize=2, nthreads=1,
                          splitmode=sm, blocksize=a.nbytes)
                r = res.setdefault((layout, split), [0, 0])
                r[0] += a.nbytes
                r[1] += len(blosc2.compress2(a, **cp))
for (layout, split), (raw, comp) in res.items():
    print(f"{layout:28s} split {split:15s} ratio {raw / comp:.3f}")
