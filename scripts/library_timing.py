"""Time two builds of the deltazig C library against each other on the benchmark's chunks, run in alternation.

A change to deltazig's encoding or decoding path is timed against main before it is merged (deltazig's AGENTS.md), and
speeds measured in separate runs can differ by about 10% on the same data (scripts/split_timing.py). Here both
libraries are loaded into one process. For each recording, the middle segment of its positions is cut into the
benchmark's chunks, and in each round, every chunk is encoded and then every chunk decoded by one library and then by
the other, with the library that goes first alternating between rounds. The shortest total time of each library over
the rounds is kept. Each library decodes its own chunks, which are compared with the input.

Both libraries are called through dz_encode and dz_decode, whose signatures are the same in every version of the
format so far. With --mode trial (the default), the options are NULL, so each library uses its own defaults (in every
version so far, the trials of the mode and the split and zstd level 1). With --mode 0 or 1, the options begin with
block_rows, mode, zstd_level, zstd_checksum and split, as in every version since the split was added, and any later
fields are 0, which means their defaults in every version so far.

Usage: python scripts/library_timing.py BASE_LIBRARY NEW_LIBRARY [--recordings ID ...] [--rounds 6]
           [--mode trial|0|1] [--out results/library_timing.csv]

Writes one row per recording, with the commit that each library was built from, the encoded sizes, the positions of
the bytes in which the two libraries' chunks differ (when every pair of chunks has the same length), and the times. It
prints each recording's ratios of the new library's times to the base library's, and their median in each group.
"""
import argparse
import csv
import ctypes
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
CODES = {np.dtype("uint8"): 0x00, np.dtype("uint16"): 0x01, np.dtype("uint32"): 0x02, np.dtype("uint64"): 0x03,
         np.dtype("int8"): 0x10, np.dtype("int16"): 0x11, np.dtype("int32"): 0x12, np.dtype("int64"): 0x13}
MODE_TRIAL = -1
SPLIT_TRIAL = -1
FIELDS = ["group", "recording", "channels", "chunk_rows", "chunks", "raw_bytes", "mode", "base_commit", "new_commit",
          "base_bytes", "new_bytes", "differing_positions", "base_encode_s", "new_encode_s", "base_decode_s",
          "new_decode_s"]


class Options(ctypes.Structure):
    """The fields that begin dz_encode_options, followed by room for later fields, which are left at 0."""
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("zstd_checksum", ctypes.c_int), ("split", ctypes.c_int), ("later", ctypes.c_uint8 * 64)]


def commit(path):
    """The commit of the repository that holds the library, with "-dirty" if its C sources differ from it."""
    c_dir = Path(path).resolve().parent.parent
    try:
        head = subprocess.run(["git", "-C", str(c_dir), "rev-parse", "--short", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(c_dir), "status", "--porcelain", "--", "src", "include"],
                               check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


class Library:
    def __init__(self, path, mode):
        self.lib = ctypes.CDLL(str(path))
        self.lib.dz_context_create.restype = ctypes.c_void_p
        self.lib.dz_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        self.lib.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_void_p]
        self.context = ctypes.c_void_p(self.lib.dz_context_create())
        self.options = None if mode == MODE_TRIAL else ctypes.byref(Options(0, mode, 1, 0, SPLIT_TRIAL))
        self.commit = commit(path)

    def encode(self, x, code, shape, out):
        size = ctypes.c_size_t()
        status = self.lib.dz_encode(self.context, x.ctypes.data, code, x.ndim, shape, self.options, out.ctypes.data,
                                    out.nbytes, ctypes.byref(size))
        if status != 0:
            raise RuntimeError(f"dz_encode returned {status}")
        return out[:size.value]

    def decode(self, chunk, out):
        status = self.lib.dz_decode(self.context, chunk.ctypes.data, chunk.nbytes, out.ctypes.data, out.nbytes, None)
        if status != 0:
            raise RuntimeError(f"dz_decode returned {status}")


def run_once(library, chunks, code, shape, buffers, decoded):
    """The times to encode every chunk and then to decode every chunk, and the encoded chunks."""
    start = time.perf_counter()
    encoded = [library.encode(x, code, shape, b) for x, b in zip(chunks, buffers)]
    middle = time.perf_counter()
    for e in encoded:
        library.decode(e, decoded)
    return middle - start, time.perf_counter() - middle, encoded


def measure(rec, libraries, rounds, mode):
    path = rec.segment_path(rec.positions[len(rec.positions) // 2])
    x = np.load(path, allow_pickle=False)
    rows = rec.chunk_samples
    chunks = [np.ascontiguousarray(x[i:i + rows]) for i in range(0, len(x) - rows + 1, rows)]
    code = CODES[x.dtype]
    shape = (ctypes.c_uint64 * 2)(rows, x.shape[1])
    capacity = 2 * chunks[0].nbytes + (1 << 20)
    buffers = [[np.empty(capacity, dtype=np.uint8) for _ in chunks] for _ in libraries]
    decoded = np.empty_like(chunks[0])
    best = [[np.inf, np.inf] for _ in libraries]
    last = [None, None]
    for r in range(rounds):
        for k in ((0, 1) if r % 2 == 0 else (1, 0)):
            e, d, last[k] = run_once(libraries[k], chunks, code, shape, buffers[k], decoded)
            best[k] = [min(best[k][0], e), min(best[k][1], d)]
    for k in (0, 1):
        for c, x_chunk in zip(last[k], chunks):
            libraries[k].decode(c, decoded)
            if not np.array_equal(decoded, x_chunk):
                raise AssertionError(f"{rec.id}: a chunk of library {k} differs after decoding")
    sizes = [sum(len(c) for c in encoded) for encoded in last]
    if all(len(a) == len(b) for a, b in zip(*last)):
        differing = set()
        for a, b in zip(*last):
            differing.update(np.flatnonzero(a != b).tolist())
        positions = " ".join(map(str, sorted(differing)[:20]))
    else:
        positions = "lengths differ"
    return dict(group=rec.group, recording=rec.id, channels=x.shape[1], chunk_rows=rows, chunks=len(chunks),
                raw_bytes=sum(c.nbytes for c in chunks), mode="trial" if mode == MODE_TRIAL else mode,
                base_commit=libraries[0].commit, new_commit=libraries[1].commit, base_bytes=sizes[0],
                new_bytes=sizes[1], differing_positions=positions, base_encode_s=f"{best[0][0]:.6f}",
                new_encode_s=f"{best[1][0]:.6f}", base_decode_s=f"{best[0][1]:.6f}", new_decode_s=f"{best[1][1]:.6f}")


def summarize(rows):
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    print(f"\n{'group':32s} {'n':>3s} {'encode':>7s} {'decode':>7s}  (median of the new library's time / the base's)")
    for group, rs in by_group.items():
        enc = statistics.median(float(r["new_encode_s"]) / float(r["base_encode_s"]) for r in rs)
        dec = statistics.median(float(r["new_decode_s"]) / float(r["base_decode_s"]) for r in rs)
        print(f"{group:32s} {len(rs):3d} {enc:7.3f} {dec:7.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_library", type=Path)
    ap.add_argument("new_library", type=Path)
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--mode", choices=["trial", "0", "1"], default="trial")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "library_timing.csv")
    args = ap.parse_args(argv)
    mode = MODE_TRIAL if args.mode == "trial" else int(args.mode)
    libraries = [Library(args.base_library, mode), Library(args.new_library, mode)]
    rows = []
    for rec in manifest.select(args.recordings):
        if not rec.segment_path(rec.positions[len(rec.positions) // 2]).exists():
            print(f"{rec.id}: no segment; run python -m elc.extract {rec.id}")
            continue
        row = measure(rec, libraries, args.rounds, mode)
        rows.append(row)
        print(f"{rec.id:28s} ch {row['channels']:4d}  encode {float(row['new_encode_s']) / float(row['base_encode_s']):.3f}"
              f"  decode {float(row['new_decode_s']) / float(row['base_decode_s']):.3f}"
              f"  differing bytes {row['differing_positions'] or 'none'}", flush=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
