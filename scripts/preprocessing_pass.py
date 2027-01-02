"""Time one SpikeInterface preprocessing pass over recordings stored with different codecs, and the decoding in it.

The pass is a band-pass filter (300 to 6000 Hz), a global median reference and a global whitening, in float32, computed
in windows of one second by one process with one thread. Its output is discarded. The whitening matrix is estimated once
per recording, before the timed passes, so every pass does the same arithmetic.

No HDF5 filter of the deltazig format exists, so every codec is read in the same way: the chunks (one second of all
channels) are stored in an HDF5 file with direct chunk writes, and the recording object that SpikeInterface reads from
fetches each chunk's bytes with a direct chunk read, decodes the whole chunk, and copies the requested samples out. This
is the work that h5py and an HDF5 filter do. Chunks without compression are read in the same way and give the time of
the pass without decoding. --check-h5py reads the gzip chunks also through h5py and the deflate filter of HDF5, to
compare the two ways.

The filter needs samples on both sides of each window, so each window touches the chunk before and the chunk after its
own. HDF5's chunk cache (1 MiB by default, 8 MiB since HDF5 2.0) is smaller than a chunk here (23 MB), so a chunk is
decoded again for each window that touches it, about three times in all. The "no cache" reader does the same. The "cache"
reader keeps the last three chunks, so each chunk is decoded once.

For each recording, the first seconds (5 by default) of each of the three extracted segments are joined. In each round, every combination of codec
and reader is timed once, in an order shuffled with a fixed seed. The files are read before the timed passes, so they
are in the operating system's cache, and the times have no disk access.

Usage: DELTAZIG_LIBRARY=... python scripts/preprocessing_pass.py --workdir DIR [--recordings ID ...] [--rounds 5]
           [--seconds 5] [--check-h5py] [--out results/preprocessing_pass.csv]
       python scripts/preprocessing_pass.py --summarize results/preprocessing_pass.csv
"""
import argparse
import csv
import os
import random
import statistics
import subprocess
import sys
import time
import zlib
from collections import OrderedDict
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"  # read when NumPy and its libraries are loaded, below

import h5py
import numpy as np
import spikeinterface.preprocessing as spre
from numcodecs.pcodec import PCodec
from spikeinterface.core import BaseRecording, BaseRecordingSegment
from spikeinterface.preprocessing.whiten import compute_whitening_matrix

from elc import deltazig_c, manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-zad025-ap", "mohapatra-m489-ap", "steinmetz-motion2-np2-ap", "allen-vbn-1044385384-ap"]
FILTER_ID = 256  # HDF5 reserves filter IDs 256 to 511 for testing
FIELDS = ["recording", "codec", "reader", "round", "order", "windows", "raw_bytes", "stored_bytes", "chunks_decoded",
          "total_s", "fetch_s", "decode_s", "timestamp", "load_1min", "power"]

_pcodec = PCodec(level=12)


def _pcodec_decode(b, shape, dtype):
    return np.ascontiguousarray(np.frombuffer(_pcodec.decode(b), dtype=dtype).reshape(shape[::-1]).T)


# The encoder and the decoder of a chunk, as in elc.codecs.
CODECS = {
    "none": (lambda x: x.tobytes(), lambda b, shape, dtype: np.frombuffer(b, dtype=dtype).reshape(shape)),
    "gzip-4": (lambda x: zlib.compress(x.tobytes(), 4),
               lambda b, shape, dtype: np.frombuffer(zlib.decompress(b), dtype=dtype).reshape(shape)),
    "pcodec-12-cm": (lambda x: _pcodec.encode(np.ascontiguousarray(x.T)), _pcodec_decode),
    "deltazig-pr13": (lambda x: deltazig_c.encode(x), deltazig_c.decode),
    "deltazig-pr13-prediction": (lambda x: deltazig_c.encode(x, predictor=deltazig_c.PREDICTOR_TRIAL),
                                 deltazig_c.decode),
}


class Chunks:
    """The chunks of one file, which are fetched, decoded and, with a cache, kept."""

    def __init__(self, path, codec, cached):
        self.file = h5py.File(path, "r")
        self.data = self.file["data"]
        self.decode = CODECS[codec][1]
        self.cached = cached
        self.kept = OrderedDict()
        self.fetch_s = self.decode_s = 0.0
        self.decoded = 0

    def chunk(self, i):
        if i in self.kept:
            return self.kept[i]
        t0 = time.perf_counter()
        b = self.data.id.read_direct_chunk((i * self.data.chunks[0], 0))[1]
        t1 = time.perf_counter()
        x = self.decode(b, self.data.chunks, self.data.dtype)
        self.decode_s += time.perf_counter() - t1
        self.fetch_s += t1 - t0
        self.decoded += 1
        if self.cached:
            self.kept[i] = x
            if len(self.kept) > 3:
                self.kept.popitem(last=False)
        return x

    def read(self, start, stop):
        rows = self.data.chunks[0]
        out = np.empty((stop - start, self.data.shape[1]), self.data.dtype)
        for i in range(start // rows, (stop - 1) // rows + 1):
            lo, hi = max(start, i * rows), min(stop, (i + 1) * rows)
            out[lo - start:hi - start] = self.chunk(i)[lo - i * rows:hi - i * rows]
        return out


class H5pyChunks:
    """Reads through h5py and HDF5's own filter, whose time has no separate part for decoding."""

    def __init__(self, path):
        self.data = h5py.File(path, "r")["data"]
        self.fetch_s = self.decode_s = 0.0
        self.decoded = 0

    def read(self, start, stop):
        t0 = time.perf_counter()
        out = self.data[start:stop]
        self.decode_s += time.perf_counter() - t0
        return out


class Segment(BaseRecordingSegment):
    def __init__(self, chunks, rate):
        super().__init__(sampling_frequency=rate)
        self.chunks = chunks

    def get_num_samples(self):
        return self.chunks.data.shape[0]

    def get_traces(self, start_frame=None, end_frame=None, channel_indices=None):
        x = self.chunks.read(start_frame or 0, self.get_num_samples() if end_frame is None else end_frame)
        return x if channel_indices is None else x[:, channel_indices]


class Recording(BaseRecording):
    def __init__(self, chunks, rate):
        super().__init__(rate, np.arange(chunks.data.shape[1]), chunks.data.dtype)
        self.chunks = chunks
        self.add_recording_segment(Segment(chunks, rate))


def write(path, x, rows, codec):
    encode, decode = CODECS[codec]
    with h5py.File(path, "w") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((rows, x.shape[1]))
        if codec == "gzip-4":
            dcpl.set_deflate(4)
        elif codec != "none":
            dcpl.set_filter(FILTER_ID, h5py.h5z.FLAG_OPTIONAL, ())
        space = h5py.h5s.create_simple(x.shape)
        d = h5py.h5d.create(f.id, b"data", h5py.h5t.py_create(x.dtype), space, dcpl)
        for i in range(0, len(x), rows):
            c = np.ascontiguousarray(x[i:i + rows])
            b = encode(c)
            if not np.array_equal(decode(b, c.shape, c.dtype), c):
                raise AssertionError(f"{path.name}: the chunk at {i} differs after decoding")
            d.write_direct_chunk((i, 0), b)


def filtered(recording):
    rec = spre.bandpass_filter(recording, freq_min=300.0, freq_max=6000.0, dtype="float32")
    return spre.common_reference(rec, reference="global", operator="median")


def power():
    if sys.platform != "darwin":
        return "unknown"
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC" if "AC Power" in out else "battery" if "Battery Power" in out else "unknown"


def run_pass(chunks, rate, whitening):
    """The time of one pass, in windows of one second."""
    rec = spre.whiten(filtered(Recording(chunks, rate)), W=whitening[0], M=whitening[1], dtype="float32")
    n, rows = rec.get_num_samples(), chunks.data.chunks[0]
    t0 = time.perf_counter()
    for start in range(0, n, rows):
        rec.get_traces(start_frame=start, end_frame=min(start + rows, n))
    return time.perf_counter() - t0


def measure(rec, a, writer, out_file):
    rows = rec.chunk_samples
    paths = {c: a.workdir / f"{rec.id}-{c}.h5" for c in CODECS}
    x = np.concatenate([np.load(p, mmap_mode="r")[:a.seconds * rows] for p in rec.segment_paths()])
    for codec, path in paths.items():
        write(path, x, rows, codec)
    raw, windows = x.nbytes, len(x) // rows
    del x
    source = filtered(Recording(Chunks(paths["none"], "none", False), rec.rate))
    w, m = compute_whitening_matrix(source, "global", dict(seed=0, num_chunks_per_segment=10), apply_mean=False)[:2]
    whitening = (w.astype("float32"), None if m is None else m.astype("float32"))
    for path in paths.values():
        path.read_bytes()
    cases = [(c, r) for c in CODECS for r in ("no cache", "cache")]
    if a.check_h5py:
        cases.append(("gzip-4", "h5py"))
    shuffle = random.Random(f"{a.seed} {rec.id}")
    run_pass(Chunks(paths["none"], "none", False), rec.rate, whitening)  # not recorded: the first pass loads libraries
    for r in range(a.rounds):
        for order, (codec, reader) in enumerate(shuffle.sample(cases, len(cases))):
            path = paths[codec]
            chunks = H5pyChunks(path) if reader == "h5py" else Chunks(path, codec, reader == "cache")
            total = run_pass(chunks, rec.rate, whitening)
            writer.writerow(dict(
                recording=rec.id, codec=codec, reader=reader, round=r, order=order, windows=windows, raw_bytes=raw,
                stored_bytes=path.stat().st_size, chunks_decoded=chunks.decoded, total_s=f"{total:.6f}",
                fetch_s=f"{chunks.fetch_s:.6f}", decode_s=f"{chunks.decode_s:.6f}", timestamp=f"{time.time():.1f}",
                load_1min=f"{os.getloadavg()[0]:.2f}", power=power()))
            out_file.flush()
            print(f"{rec.id:26s} {r} {codec:25s} {reader:9s} {total:7.2f} s, decoding {chunks.decode_s:6.3f} s "
                  f"({100 * chunks.decode_s / total:4.1f}%), {chunks.decoded} chunks", flush=True)


def summarize(path):
    """Medians over the rounds: the time of the pass, the share spent on decoding, and the time added to the pass over
    the chunks without compression."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    groups = OrderedDict()
    for r in sorted(rows, key=lambda r: (r["recording"], r["reader"], list(CODECS).index(r["codec"]))):
        groups.setdefault((r["recording"], r["reader"], r["codec"]), []).append(r)
    total = {k: statistics.median(float(r["total_s"]) for r in g) for k, g in groups.items()}
    print(f"{'recording':26s} {'reader':9s} {'codec':25s} {'total s':>8s} {'decoding':>9s} {'added':>7s}")
    for (x, reader, codec), g in groups.items():
        share = statistics.median(float(r["decode_s"]) / float(r["total_s"]) for r in g)
        base = total[x, "no cache" if reader == "h5py" else reader, "none"]
        print(f"{x:26s} {reader:9s} {codec:25s} {total[x, reader, codec]:8.2f} {share:9.1%} "
              f"{total[x, reader, codec] / base - 1:+7.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", type=Path, help="directory for the HDF5 files")
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seconds", type=int, default=5, help="seconds of each of the three segments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-h5py", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "preprocessing_pass.csv")
    ap.add_argument("--summarize", type=Path)
    a = ap.parse_args(argv)
    if a.summarize:
        return summarize(a.summarize)
    if a.workdir is None:
        ap.error("--workdir is needed")
    a.workdir.mkdir(parents=True, exist_ok=True)
    print(f"deltazig {deltazig_c.versions()}, HDF5 {h5py.version.hdf5_version}")
    with open(a.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for rec in manifest.select(a.recordings):
            measure(rec, a, writer, f)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
