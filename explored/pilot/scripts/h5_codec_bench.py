"""Write each AP segment with several HDF5 codec settings using the locally built Blosc2 plugin (deltazig filter,
optional fast narrow-block copy), then read it back in 1 s batches through h5py, single-threaded.

Run with HDF5_PLUGIN_PATH pointing at the local plugin directory; hdf5plugin is deliberately not imported, so the
local build is the only Blosc2 filter HDF5 can load.
"""
import ctypes
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["BLOSC_NTHREADS"] = "1"

import h5py
import numpy as np

SEGS, ENC, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
assert "HDF5_PLUGIN_PATH" in os.environ
CHUNK, NC = 30_000, 384
ZSTD, SHUFFLE, BITSHUFFLE, BYTEDELTA, DELTAZIG = 5, 1, 2, 35, 37

lib = ctypes.CDLL(ENC)
lib.b2enc.restype = ctypes.c_int64
lib.b2enc.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int8, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                      ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))]
lib.b2enc_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]


def encode(c, blocks, filters, meta, clevel):
    shape = np.array(c.shape, dtype=np.int64)
    bs = np.array(blocks, dtype=np.int32)
    f = np.zeros(6, np.uint8); f[:len(filters)] = filters
    m = np.zeros(6, np.uint8); m[:len(meta)] = meta
    out = ctypes.POINTER(ctypes.c_uint8)()
    n = lib.b2enc(c.ctypes.data, c.nbytes, 2, shape.ctypes.data, bs.ctypes.data, 2, f.ctypes.data, m.ctypes.data,
                  ZSTD, clevel, ctypes.byref(out))
    assert n > 0
    b = ctypes.string_at(out, n)
    lib.b2enc_free(out)
    return b


# name: (kind, params). kind "h5py" writes through the HDF5 filter pipeline; "direct" encodes with b2enc.
CONFIGS = {
    "gzip 4": ("h5py", dict(compression="gzip", compression_opts=4)),
    "Blosc2 zstd6 bitshuffle, default blocks": ("h5py", dict(compression=32026, compression_opts=(0, 0, 0, 0, 6, BITSHUFFLE, ZSTD))),
    "Blosc2 zstd1 shuffle+bytedelta, (30000,1)": ("direct", ((30000, 1), [SHUFFLE, BYTEDELTA], [0, 2], 1)),
    "deltazig+shuffle zstd1, (30000,1)": ("direct", ((30000, 1), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (7500,1)": ("direct", ((7500, 1), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (2000,1)": ("direct", ((2000, 1), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (30000,16)": ("direct", ((30000, 16), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (3750,16)": ("direct", ((3750, 16), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (512,384)": ("direct", ((512, 384), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (2000,384)": ("direct", ((2000, 384), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (7500,384)": ("direct", ((7500, 384), [DELTAZIG, SHUFFLE], [0, 0], 1)),
    "deltazig+shuffle zstd1, (30000,384)": ("direct", ((30000, 384), [DELTAZIG, SHUFFLE], [0, 0], 1)),
}
only = sys.argv[4:] or list(CONFIGS)

OUT.mkdir(parents=True, exist_ok=True)
segs = sorted(SEGS.glob("*.npy"))
print(f"{'config':44s} {'ratio':>6s} {'enc MB/s':>9s} {'dec MB/s':>9s} {'dec fast copy':>14s}", flush=True)
for name in only:
    kind, p = CONFIGS[name]
    raw = comp = enc = 0
    dec = {"0": 0.0, "1": 0.0}
    for seg in segs:
        x = np.load(seg)
        with tempfile.NamedTemporaryFile(suffix=".h5", dir=OUT) as tf:
            with h5py.File(tf.name, "w") as f:
                if kind == "h5py":
                    d = f.create_dataset("x", shape=x.shape, dtype=x.dtype, chunks=(CHUNK, NC), **p)
                    t0 = time.perf_counter()
                    for i in range(0, x.shape[0], CHUNK):
                        d[i:i + CHUNK] = x[i:i + CHUNK]
                    f.flush()
                    enc += time.perf_counter() - t0
                else:
                    blocks, filters, meta, clevel = p
                    d = f.create_dataset("x", shape=x.shape, dtype=x.dtype, chunks=(CHUNK, NC),
                                         compression=32026, compression_opts=(0, 0, 0, 0, clevel, SHUFFLE, ZSTD))
                    for i in range(0, x.shape[0], CHUNK):
                        c = np.ascontiguousarray(x[i:i + CHUNK])
                        t0 = time.perf_counter()
                        b = encode(c, blocks, filters, meta, clevel)
                        enc += time.perf_counter() - t0
                        d.id.write_direct_chunk((i, 0), b)
                comp += d.id.get_storage_size()
            raw += x.nbytes
            modes = ("0", "1") if kind == "direct" else ("0",)
            for mode in modes:
                os.environ["B2ND_FAST_NARROW_COPY"] = mode
                best = np.inf
                for _ in range(2):
                    with h5py.File(tf.name, "r", driver="core", backing_store=False) as f:
                        d = f["x"]
                        t0 = time.perf_counter()
                        parts = [d[i:i + CHUNK] for i in range(0, x.shape[0], CHUNK)]
                        best = min(best, time.perf_counter() - t0)
                    assert np.array_equal(np.concatenate(parts), x), f"{name} mismatch on {seg.name}"
                dec[mode] += best
    fast = f"{raw / dec['1'] / 1e6:14.0f}" if dec["1"] else f"{'n/a':>14s}"
    print(f"{name:44s} {raw / comp:6.2f} {raw / enc / 1e6:9.0f} {raw / dec['0'] / 1e6:9.0f} {fast}", flush=True)
