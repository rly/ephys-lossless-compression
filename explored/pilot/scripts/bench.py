"""Single-threaded lossless codec comparison on Neuropixels AP segments, 1 s x 384 channel chunks."""
import os

os.environ["BLOSC_NTHREADS"] = "1"

import json
import sys
import tempfile
import time
import uuid
from pathlib import Path

import h5py
import hdf5plugin
import mtscomp
import numpy as np
from numcodecs.pcodec import PCodec
from wavpack_numcodecs.wavpack import WavPack

SEGS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
CHUNK = 30_000  # 1 s at 30 kHz


def h5_codec(filter_kwargs, transpose=False):
    """Write and read through h5py; transpose stores a (channels, time) dataset with (384, 30000) chunks."""
    def run(x):
        with h5py.File(f"{uuid.uuid4()}.h5", "w", driver="core", backing_store=False) as f:
            shape = x.shape[::-1] if transpose else x.shape
            chunks = (x.shape[1], CHUNK) if transpose else (CHUNK, x.shape[1])
            d = f.create_dataset("x", shape=shape, dtype=x.dtype, chunks=chunks, **filter_kwargs)
            t0 = time.perf_counter()
            d[...] = x.T if transpose else x
            f.flush()
            t1 = time.perf_counter()
            y = d[...]
            y = np.ascontiguousarray(y.T) if transpose else y
            t2 = time.perf_counter()
            return d.id.get_storage_size(), t1 - t0, t2 - t1, y
    return run


def numcodec(codec, transpose=False):
    def run(x):
        nbytes, enc, dec, out = 0, 0.0, 0.0, []
        for i in range(0, x.shape[0], CHUNK):
            c = x[i:i + CHUNK]
            t0 = time.perf_counter()
            buf = codec.encode(np.ascontiguousarray(c.T) if transpose else c)
            t1 = time.perf_counter()
            raw = codec.decode(buf)
            y = np.frombuffer(raw, dtype=x.dtype)
            y = y.reshape(c.shape[::-1]).T if transpose else y.reshape(c.shape)
            y = np.ascontiguousarray(y)
            t2 = time.perf_counter()
            nbytes += len(buf)
            enc += t1 - t0
            dec += t2 - t1
            out.append(y)
        return nbytes, enc, dec, np.concatenate(out)
    return run


def mts(x):
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        x.tofile(td / "x.bin")
        t0 = time.perf_counter()
        mtscomp.compress(td / "x.bin", td / "x.cbin", td / "x.ch", sample_rate=30000., n_channels=x.shape[1],
                         dtype=x.dtype, n_threads=1, check_after_compress=False, chunk_duration=1.)
        t1 = time.perf_counter()
        r = mtscomp.Reader(n_threads=1, check_after_decompress=False)
        r.open(td / "x.cbin", td / "x.ch")
        y = r[:]
        r.close()
        t2 = time.perf_counter()
        size = (td / "x.cbin").stat().st_size + (td / "x.ch").stat().st_size
        return size, t1 - t0, t2 - t1, y


CODECS = {
    "gzip4 (current)": h5_codec(dict(compression="gzip", compression_opts=4)),
    "blosc2 zstd1 bitshuffle": h5_codec(dict(**hdf5plugin.Blosc2(cname="zstd", clevel=1, filters=hdf5plugin.Blosc2.BITSHUFFLE))),
    "blosc2 zstd6 bitshuffle": h5_codec(dict(**hdf5plugin.Blosc2(cname="zstd", clevel=6, filters=hdf5plugin.Blosc2.BITSHUFFLE))),
    "blosc2 zstd9 bitshuffle": h5_codec(dict(**hdf5plugin.Blosc2(cname="zstd", clevel=9, filters=hdf5plugin.Blosc2.BITSHUFFLE))),
    "gzip4, channel-major": h5_codec(dict(compression="gzip", compression_opts=4), transpose=True),
    "blosc2 zstd6 bitshuffle, channel-major": h5_codec(dict(**hdf5plugin.Blosc2(cname="zstd", clevel=6, filters=hdf5plugin.Blosc2.BITSHUFFLE)), transpose=True),
    "pcodec 8, time-major": numcodec(PCodec(level=8)),
    "pcodec 8, channel-major": numcodec(PCodec(level=8), transpose=True),
    "wavpack 3 lossless (Allen)": numcodec(WavPack(level=3, bps=None, num_encoding_threads=1, num_decoding_threads=1)),
    "mtscomp (IBL defaults)": mts,
}

only = sys.argv[3:] or list(CODECS)
OUT.mkdir(parents=True, exist_ok=True)
for name in only:
    rows = []
    for seg in sorted(SEGS.glob("*.npy")):
        x = np.load(seg)
        size, enc, dec, y = CODECS[name](x)
        assert y.shape == x.shape and np.array_equal(y, x), f"{name} not lossless on {seg.name}"
        rows.append(dict(seg=seg.stem, raw=x.nbytes, comp=size, enc=enc, dec=dec))
        print(f"{name:28s} {seg.stem:22s} ratio {x.nbytes / size:5.3f} enc {x.nbytes / enc / 1e6:7.1f} MB/s dec {x.nbytes / dec / 1e6:7.1f} MB/s", flush=True)
    (OUT / f"{name.split(' (')[0].replace(' ', '_').replace(',', '')}.json").write_text(json.dumps(dict(codec=name, rows=rows)))
