"""Delta + zigzag along each block as a Blosc2 user-defined filter (Python callbacks, ratio check only)."""
import sys
from pathlib import Path

import blosc2
import numpy as np

FID = 200


def forward(src, dst, meta, schunk):
    x = src.view(np.int16)
    e = np.diff(x, prepend=np.int16(0))
    dst[:] = ((e << 1) ^ (e >> 15)).view(np.uint8)


def backward(src, dst, meta, schunk):
    u = src.view(np.uint16)
    e = (u >> 1).astype(np.int16) ^ -(u & 1).astype(np.int16)
    dst[:] = np.cumsum(e, dtype=np.int16).view(np.uint8)


blosc2.register_filter(FID, forward, backward, "deltazig")
cp = dict(codec=blosc2.Codec.ZSTD, clevel=1, filters=[FID, blosc2.Filter.SHUFFLE], filters_meta=[0, 0], typesize=2,
          nthreads=1)
raw = comp = 0
for seg in sorted(Path(sys.argv[1]).glob("*.npy"))[::4]:
    x = np.load(seg)
    for i in range(0, x.shape[0], 30000):
        c = x[i:i + 30000]
        a = blosc2.asarray(c, chunks=c.shape, blocks=(30000, 1), cparams=cp, dparams={"nthreads": 1})
        assert np.array_equal(a[:], c)
        raw += c.nbytes
        comp += len(a.to_cframe())
print(f"user filter delta+zigzag -> shuffle -> zstd1, (30000, 1) blocks: ratio {raw / comp:.2f}")
