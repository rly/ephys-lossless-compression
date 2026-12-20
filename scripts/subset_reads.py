"""Time reads of a few channels over a time window from HDF5 files compressed with gzip and with the deltazig format.

For each recording, the middle segment is written to one HDF5 file per configuration, with one-second chunks of all
channels. The gzip file is written and read through h5py. No HDF5 filter of the deltazig format exists, so its chunks
are encoded by the C library and stored with direct chunk writes, in a dataset whose filter pipeline names a filter ID
that HDF5 reserves for testing. Each deltazig file is read in two ways:

- chunks: each chunk's compressed bytes are read with a direct chunk read, the whole chunk is decoded, and the
  requested channels are copied out. This is the work that an HDF5 filter does, which decodes every chunk it touches.
- tiles: each chunk's compressed bytes are read with a direct chunk read, and only the tiles that hold the requested
  channels are decoded (dz_decode_region).

Column groups of fewer than all channels, and dz_decode_region, need a build of the deltazig repository's
column-groups branch (DELTAZIG_LIBRARY). The time is the faster of three reads of the whole segment. The files are read
right after they are written, so they are in the operating system's cache, and the times measure decompression and
copying, not disk access.

Usage: python scripts/subset_reads.py [--recordings ID ...] [--workdir DIR]
"""
import argparse
import csv
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from elc import deltazig_c, manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-cshl047-ap", "buzsaki-ms21-128", "ibl-cshl047-lf"]
# Column groups of the deltazig configurations, as functions of the number of channels; None for gzip.
CONFIGS = {
    "gzip-4": None,
    "deltazig-v0.1": lambda c: 0,
    "deltazig-groups-64ch": lambda c: min(64, c),
    "deltazig-groups-16ch": lambda c: min(16, c),
    "deltazig-groups-1ch": lambda c: 1,
}
TEST_FILTER_ID = 256  # HDF5 reserves filter IDs 256 to 511 for testing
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
            return
        d = f.create_dataset("x", shape=x.shape, dtype=x.dtype, chunks=(rows, x.shape[1]),
                             compression=TEST_FILTER_ID, allow_unknown_filter=True)
        group_columns = CONFIGS[config](x.shape[1])
        for i in range(x.shape[0] // rows):
            chunk = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
            d.id.write_direct_chunk((i * rows, 0), deltazig_c.encode(chunk, group_columns=group_columns))


def read_h5py(path, c0, c1):
    with h5py.File(path, "r") as f:
        return f["x"][:, c0:c1]


def read_chunks(path, rows, c0, c1, region):
    with h5py.File(path, "r") as f:
        d = f["x"]
        n = d.shape[0] // rows
        out = np.empty((n * rows, c1 - c0), d.dtype)
        for i in range(n):
            _, buf = d.id.read_direct_chunk((i * rows, 0))
            if region:
                out[i * rows:(i + 1) * rows] = deltazig_c.decode_region(buf, (0, rows), (c0, c1), d.dtype)
            else:
                out[i * rows:(i + 1) * rows] = deltazig_c.decode(buf, (rows, d.shape[1]), d.dtype)[:, c0:c1]
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--workdir", type=Path, default=None, help="directory for the HDF5 files (default: a temporary one)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "subset_reads.csv")
    args = ap.parse_args(argv)
    if not deltazig_c.supports_column_groups():
        raise SystemExit(f"the deltazig library at {deltazig_c.library_path()} was not built from the column-groups "
                         "branch; set DELTAZIG_LIBRARY")
    library = deltazig_c.versions()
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
                if CONFIGS[config] is None:
                    paths = {"h5py": lambda a, b: read_h5py(path, a, b)}
                else:
                    paths = {"chunks": lambda a, b: read_chunks(path, rows, a, b, region=False),
                             "tiles": lambda a, b: read_chunks(path, rows, a, b, region=True)}
                for name, read in paths.items():
                    for k in widths:
                        a, b = (0, C) if k == C else (c0, c0 + k)
                        t, got = best_time(lambda: read(a, b))
                        if not np.array_equal(got, x[:, a:b]):
                            raise AssertionError(f"{rid} {config} {name}: channels {a}:{b} differ")
                        rows_out.append(dict(recording=rid, config=config, file_mb=round(size / 1e6, 2), path=name,
                                             channels=k, first_channel=a, seconds_of_data=round(x.shape[0] / rec.rate, 3),
                                             read_ms=round(t * 1e3, 2),
                                             deltazig_commit=library["deltazig_commit"] if CONFIGS[config] is not None else "",
                                             libzstd=library["libzstd"] if CONFIGS[config] is not None else ""))
                        print(f"{rid:18s} {config:22s} {name:6s} {k:4d} channels  {t * 1e3:8.1f} ms", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
