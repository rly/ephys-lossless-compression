"""Time reads of a few channels over a time window from HDF5 files compressed with gzip and with deltazig.

For each recording, the middle segment is written to one HDF5 file per configuration, with one-second chunks of all
channels. Each file is then read in two ways:

- h5py: a slice of the dataset, read through the HDF5 filter pipeline, which decompresses every chunk it touches
  whole.
- blocks: each chunk's compressed bytes are read with a direct chunk read, and only the Blosc2 blocks that overlap the
  requested channels are decompressed (blosc2_deltazig.decode_slice). This applies to the Blosc2 files only.

The time is the faster of three reads of the whole segment. The files are read right after they are written, so they
are in the operating system's cache, and the times measure decompression and copying, not disk access.

Usage: python scripts/subset_reads.py [--recordings ID ...] [--workdir DIR]
"""
import argparse
import csv
import tempfile
import time
from pathlib import Path

import blosc2_deltazig as bd

bd.use_plugin()

import blosc2  # noqa: E402
import h5py  # noqa: E402  (HDF5_PLUGIN_PATH must be set before h5py loads a filter plugin)
import numpy as np  # noqa: E402

from elc import manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-cshl047-ap", "buzsaki-ms21-128", "ibl-cshl047-lf"]
# Block shapes as functions of the chunk shape (rows, channels); None for gzip. deltazig uses its time difference alone.
CONFIGS = {
    "gzip-4": None,
    "deltazig": lambda r, c: bd.time_blocks((r, c)),
    "deltazig-64ch": lambda r, c: (r, min(64, c)),
    "deltazig-16ch": lambda r, c: (r, min(16, c)),
    "deltazig-1ch": lambda r, c: (r, 1),
}
REPEATS = 3


def best_time(f):
    best = float("inf")
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t0)
    return best, out


def write(path, x, rows, config):
    with h5py.File(path, "w") as f:
        if CONFIGS[config] is None:
            f.create_dataset("x", data=x, chunks=(rows, x.shape[1]), compression="gzip", compression_opts=4)
        else:
            bd.write_dataset(f, "x", x, (rows, x.shape[1]), CONFIGS[config](rows, x.shape[1]),
                             filters_meta=(bd.Deltazig.TIME,))


def read_h5py(path, c0, c1):
    with h5py.File(path, "r") as f:
        return f["x"][:, c0:c1]


def read_blocks(path, rows, c0, c1):
    with h5py.File(path, "r") as f:
        d = f["x"]
        n = d.shape[0] // rows
        out = np.empty((n * rows, c1 - c0), d.dtype)
        for i in range(n):
            _, buf = d.id.read_direct_chunk((i * rows, 0))
            out[i * rows:(i + 1) * rows] = bd.decode_slice(buf, (0, c0), (rows, c1), d.dtype)
        return out


def python_blosc2_reads(path, rows):
    """Whether python-blosc2, which b2h5py uses to slice Blosc2 chunks, decodes a chunk of this file."""
    with h5py.File(path, "r") as f:
        d = f["x"]
        _, buf = d.id.read_direct_chunk((0, 0))
        try:
            got = blosc2.ndarray_from_cframe(buf)[:, :1]
        except Exception as e:  # noqa: BLE001  (any failure means python-blosc2 cannot read the chunk)
            return f"no ({type(e).__name__})"
        return "yes" if np.array_equal(np.asarray(got).view(d.dtype), d[:rows, :1]) else "wrong values"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--workdir", type=Path, default=None, help="directory for the HDF5 files (default: a temporary one)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "subset_reads.csv")
    args = ap.parse_args(argv)
    recs = {r.id: r for r in manifest.load()}
    rows_out = []
    with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
        for rid in args.recordings:
            rec = recs[rid]
            x = np.load(rec.segment_paths()[len(rec.positions) // 2])
            rows = rec.chunk_samples
            x = np.ascontiguousarray(x[:x.shape[0] // rows * rows])
            C = x.shape[1]
            c0 = 64 if C >= 128 else 0
            widths = [k for k in (1, 16, 64) if c0 + k <= C] + [C]
            for config in CONFIGS:
                path = Path(tmp) / f"{rid}-{config}.h5"
                write(path, x, rows, config)
                size = path.stat().st_size
                paths = {"h5py": lambda a, b: read_h5py(path, a, b)}
                if CONFIGS[config] is not None:
                    paths["blocks"] = lambda a, b: read_blocks(path, rows, a, b)
                    print(f"{rid} {config}: python-blosc2 reads the chunks: {python_blosc2_reads(path, rows)}")
                for name, read in paths.items():
                    for k in widths:
                        a, b = (0, C) if k == C else (c0, c0 + k)
                        t, got = best_time(lambda: read(a, b))
                        if not np.array_equal(got, x[:, a:b]):
                            raise AssertionError(f"{rid} {config} {name}: channels {a}:{b} differ")
                        rows_out.append(dict(recording=rid, config=config, file_mb=round(size / 1e6, 2), path=name,
                                             channels=k, first_channel=a, seconds_of_data=round(x.shape[0] / rec.rate, 3),
                                             read_ms=round(t * 1e3, 2)))
                        print(f"{rid:18s} {config:20s} {name:6s} {k:4d} channels  {t * 1e3:8.1f} ms", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
