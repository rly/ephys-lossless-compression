"""Blosc2 SHUFFLE + BYTEDELTA (built-in filters) with one-channel b2nd blocks, written as HDF5 direct chunks
and read back through the standard hdf5plugin Blosc2 filter."""
import os

os.environ["BLOSC_NTHREADS"] = "1"

import sys
import time
import uuid
from pathlib import Path

import blosc2
import h5py
import hdf5plugin
import numpy as np

SEGS = Path(sys.argv[1])
CHUNK = 30_000
F, C = blosc2.Filter, blosc2.Codec
CONFIGS = {
    "shuffle+bytedelta zstd1": ([F.SHUFFLE, F.BYTEDELTA], [0, 2], C.ZSTD, 1),
    "shuffle+bytedelta zstd6": ([F.SHUFFLE, F.BYTEDELTA], [0, 2], C.ZSTD, 6),
    "shuffle zstd1 (no delta)": ([F.SHUFFLE], [0], C.ZSTD, 1),
}
BLOCKS = [(30000, 1), (8192, 1)]

segs = sorted(SEGS.glob("*.npy"))
for name, (filters, meta, codec, level) in CONFIGS.items():
    for blocks in BLOCKS:
        cp = dict(codec=codec, clevel=level, filters=filters, filters_meta=meta, typesize=2, nthreads=1,
                  splitmode=blosc2.SplitMode.FORWARD_COMPAT_SPLIT)
        raw = comp = enc = dec = 0
        for seg in segs:
            x = np.load(seg)
            with h5py.File(f"{uuid.uuid4()}.h5", "w", driver="core", backing_store=False) as f:
                d = f.create_dataset("x", shape=x.shape, dtype=x.dtype, chunks=(CHUNK, x.shape[1]),
                                     **hdf5plugin.Blosc2(cname="zstd", clevel=level))
                t0 = time.perf_counter()
                for i in range(0, x.shape[0], CHUNK):
                    c = x[i:i + CHUNK]
                    d.id.write_direct_chunk((i, 0), blosc2.asarray(c, chunks=c.shape, blocks=blocks, cparams=cp).to_cframe())
                f.flush()
                t1 = time.perf_counter()
                y = d[...]
                t2 = time.perf_counter()
                assert np.array_equal(x, y)
                assert np.array_equal(d[CHUNK * 3:CHUNK * 4, 100:132], x[CHUNK * 3:CHUNK * 4, 100:132])
                raw += x.nbytes; comp += d.id.get_storage_size(); enc += t1 - t0; dec += t2 - t1
        print(f"{name:26s} blocks {str(blocks):12s} ratio {raw / comp:.2f} enc {raw / enc / 1e6:5.0f} MB/s dec {raw / dec / 1e6:5.0f} MB/s", flush=True)
