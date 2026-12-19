"""Write Blosc2 zstd6 bitshuffle HDF5 chunks with chosen b2nd block shapes via direct chunk writes,
read them back through the standard hdf5plugin filter (and b2h5py if installed), and measure."""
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
FILTER = hdf5plugin.Blosc2(cname="zstd", clevel=6, filters=hdf5plugin.Blosc2.BITSHUFFLE)
CPARAMS = dict(codec=blosc2.Codec.ZSTD, clevel=6, filters=[blosc2.Filter.BITSHUFFLE], typesize=2, nthreads=1,
               splitmode=blosc2.SplitMode.FORWARD_COMPAT_SPLIT)
BLOCKS = [None, (30000, 1), (8192, 1), (30000, 4)]


def run(x, blocks):
    with h5py.File(f"{uuid.uuid4()}.h5", "w", driver="core", backing_store=False) as f:
        d = f.create_dataset("x", shape=x.shape, dtype=x.dtype, chunks=(CHUNK, x.shape[1]), **FILTER)
        t0 = time.perf_counter()
        if blocks is None:
            d[...] = x
        else:
            for i in range(0, x.shape[0], CHUNK):
                c = x[i:i + CHUNK]
                a = blosc2.asarray(c, chunks=c.shape, blocks=blocks, cparams=CPARAMS)
                d.id.write_direct_chunk((i, 0), a.to_cframe())
        f.flush()
        t1 = time.perf_counter()
        y = d[...]
        t2 = time.perf_counter()
        assert np.array_equal(x, y)
        part = d[CHUNK * 3:CHUNK * 4, 100:132]  # one second of 32 channels, as in E4
        assert np.array_equal(part, x[CHUNK * 3:CHUNK * 4, 100:132])
        return d.id.get_storage_size(), t1 - t0, t2 - t1


segs = sorted(SEGS.glob("*.npy"))
for blocks in BLOCKS:
    raw = comp = enc = dec = 0
    for seg in segs:
        x = np.load(seg)
        s, e, r = run(x, blocks)
        raw += x.nbytes; comp += s; enc += e; dec += r
    print(f"blocks {str(blocks or 'filter default'):16s} ratio {raw / comp:.3f} enc {raw / enc / 1e6:6.0f} MB/s dec {raw / dec / 1e6:6.0f} MB/s", flush=True)
