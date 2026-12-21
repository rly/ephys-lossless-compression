"""Score rules that choose the split of each tile of the deltazig format (section 5, step 4, of its specification).

The byte planes of a mode are emulated in NumPy for every tile of every benchmark chunk, with tiles of the length that
section 8 of the specification recommends. The mode is set by --mode: 0 (time difference, then zigzag), 1 (time
difference, the integer Haar transform of section 5.1, then zigzag), or trial, which chooses the mode of each chunk by
section 8's trial on its first tile with s = 0, as the deltazig-v0.1 configuration does. For each split s from 0 to 7,
the length of a tile is ceil(n s / 8) bytes of low bits plus the length of each byte plane of z >>> s: 0 for a plane of
zeros, and otherwise the shorter of the plane and its zstd frame at level 1. zstd is called through the deltazig C
library, so its version is the one the library was built with. A rule's total is the sum of the lengths of the tiles
at the splits it chooses.

The rules are:

- none: s = 0 in every tile.
- best: the split that gives each tile its shortest length.
- mean-c: the floor of log2 of the mean of z plus 1, minus c, for c from 0 to 4.
- share-t: the smallest split for which at most a share t of the values have z >>> s >= 256, or 7.
- spec: share-0.01, then lowered while 2^s times the sum of the squared counts of the low s bits exceeds 9/8 n^2,
  as section 8 recommends, with s = 0 for a tile that the split makes longer than its values.
- entropy: share-0.01, then lowered while the Shannon entropy of the low s bits is below s - 0.15 bits.
- share-0.01+trial, spec+trial and entropy+trial: the rule in every tile of a chunk if it does not make the chunk's
  first tile longer than s = 0 does, and s = 0 in every tile otherwise. spec+trial is the recommendation of section 8.

Usage: python scripts/split_rules.py [--recordings ID ...] [--mode {0,1,trial}] [--out FILE]

Writes one row per recording with the raw size, the total of each rule, the share of tiles in mode 1 (except with
--mode 0), the commit that the library was built from and the version of libzstd, and prints the harmonic mean ratio
of each rule for each group. The output is results/split_rules.csv with --mode 0 and results/split_rules_mode1.csv or
results/split_rules_modetrial.csv otherwise.
"""
import argparse
import csv
import ctypes
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import deltazig_c, manifest

ROOT = Path(__file__).resolve().parents[1]
SPLITS = range(8)
BASE_RULES = ["none", "best"] + [f"mean-{c}" for c in range(5)] + ["share-0.001", "share-0.01", "share-0.05", "spec",
                                                                    "entropy"]
TRIALS = ["share-0.01", "spec", "entropy"]
RULES = BASE_RULES + [f"{r}+trial" for r in TRIALS]


def zstd_length(plane):
    """The length of the zstd frame of a plane at level 1, from the libzstd that the deltazig library uses."""
    lib = deltazig_c._load()
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    bound = lib.ZSTD_compressBound(ctypes.c_size_t(len(plane)))
    out = ctypes.create_string_buffer(bound)
    return lib.ZSTD_compress(out, bound, plane, len(plane), 1)


def plane_length(plane):
    if not plane.any():
        return 0
    return min(zstd_length(plane.tobytes()), plane.size)


def tile_length(z, s):
    h = z >> s
    return math.ceil(z.size * s / 8) + plane_length((h & 255).astype(np.uint8)) + plane_length((h >> 8).astype(np.uint8))


def share_split(z, t):
    s = 0
    while s < 7 and np.count_nonzero((z >> s) >= 256) > t * z.size:
        s += 1
    return s


def lower_by_squares(z, s):
    n = z.size
    while s > 0:
        counts = np.bincount((z & ((1 << s) - 1)).ravel(), minlength=1 << s)
        if (1 << s) * sum(int(c) * int(c) for c in counts) <= n * n + n * n // 8:
            break
        s -= 1
    return s


def lower_by_entropy(z, s):
    while s > 0:
        counts = np.bincount((z & ((1 << s) - 1)).ravel(), minlength=1 << s)
        p = counts[counts > 0] / z.size
        if -(p * np.log2(p)).sum() >= s - 0.15:
            break
        s -= 1
    return s


def tile_lengths(z):
    """The length of the tile at the split of each base rule."""
    lengths = {s: tile_length(z, s) for s in SPLITS}
    mean = float(z.mean())
    splits = {"none": 0, "best": min(SPLITS, key=lambda s: lengths[s])}
    for c in range(5):
        splits[f"mean-{c}"] = max(0, min(7, int(math.floor(math.log2(mean + 1))) - c))
    for t in (0.001, 0.01, 0.05):
        splits[f"share-{t}"] = share_split(z, t)
    first = splits["share-0.01"]
    splits["spec"] = lower_by_squares(z, first)
    splits["entropy"] = lower_by_entropy(z, first)
    out = {rule: lengths[s] for rule, s in splits.items()}
    raw = z.size * 2
    if out["spec"] > raw:
        out["spec"] = lengths[0]
    return out


def recommended_rows(rows, columns):
    row_bytes = columns * 2
    longest = min(rows, max(64, -(-65536 // row_bytes), min(2000, 1536000 // row_bytes)))
    tiles = -(-rows // longest)
    return -(-rows // tiles)


def haar(d):
    """The integer Haar transform of section 5.1 of the specification on each row of an int16 tile, in 16-bit
    arithmetic that wraps."""
    a = d.copy()
    n = a.shape[1]
    while n >= 2:
        m = n // 2
        e = a[:, 0:2 * m:2]
        o = a[:, 1:2 * m:2]
        h = o - e
        low = e + (h >> 1)
        unpaired = a[:, n - 1].copy() if n % 2 else None
        a[:, n - m:n] = h
        a[:, :m] = low
        if unpaired is not None:
            a[:, m] = unpaired
        n = m + n % 2
    return a


def zigzag(x, mode):
    """The zigzagged values of a tile after the time difference and the transform of the mode."""
    d = np.diff(x.astype(np.int32), axis=0, prepend=0).astype(np.int16)
    y = (haar(d) if mode == 1 else d).astype(np.int32)
    return ((y << 1) ^ (y >> 15)).astype(np.uint16).astype(np.int64)


def chunk_mode(chunk, tile_rows, mode):
    """The mode of every tile of a chunk: the configured mode, or with "trial", the mode of section 8's trial on the
    first tile with s = 0 (mode 0 if both give the same length)."""
    if mode != "trial":
        return int(mode)
    first = chunk[:tile_rows]
    return 1 if tile_length(zigzag(first, 1), 0) < tile_length(zigzag(first, 0), 0) else 0


def measure(rec, mode):
    totals = dict.fromkeys(RULES, 0)
    raw = 0
    tiles_in_mode1 = 0
    tiles = 0
    rows = rec.chunk_samples
    for path in rec.segment_paths():
        segment = np.load(path)
        for c in range(segment.shape[0] // rows):
            chunk = segment[c * rows:(c + 1) * rows].reshape(rows, -1)
            tile_rows = recommended_rows(rows, chunk.shape[1])
            m = chunk_mode(chunk, tile_rows, mode)
            chunk_totals = dict.fromkeys(BASE_RULES, 0)
            first = None
            for t in range(0, rows, tile_rows):
                x = chunk[t:t + tile_rows]
                z = zigzag(x, m)
                tiles_in_mode1 += m
                tiles += 1
                lengths = tile_lengths(z)
                if first is None:
                    first = lengths
                for rule in BASE_RULES:
                    chunk_totals[rule] += lengths[rule]
                raw += x.nbytes
            for rule in BASE_RULES:
                totals[rule] += chunk_totals[rule]
            for rule in TRIALS:
                won = first[rule] <= first["none"]
                totals[f"{rule}+trial"] += chunk_totals[rule] if won else chunk_totals["none"]
    return raw, totals, tiles_in_mode1 / tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recordings", nargs="+")
    parser.add_argument("--mode", choices=["0", "1", "trial"], default="0")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "results" / ("split_rules.csv" if args.mode == "0" else f"split_rules_mode{args.mode}.csv")
    library = deltazig_c.versions()
    recs = [r for r in manifest.load() if args.recordings is None or r.id in args.recordings]
    rows = []
    for rec in recs:
        if np.load(rec.segment_paths()[0], mmap_mode="r").dtype != np.int16:
            print(f"{rec.id:28s} skipped: not int16", flush=True)
            continue
        raw, totals, mode1_share = measure(rec, args.mode)
        extra = {} if args.mode == "0" else dict(mode1_share=round(mode1_share, 4))
        rows.append(dict(group=rec.group, recording=rec.id, raw_bytes=raw, **totals, **extra, **library))
        print(f"{rec.id:28s} " + "  ".join(f"{rule} {raw / totals[rule]:.3f}" for rule in ("none", "best", "spec+trial")),
              flush=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    for group, members in [("all", rows)] + sorted(by_group.items()):
        means = {rule: statistics.harmonic_mean([m["raw_bytes"] / m[rule] for m in members]) for rule in RULES}
        print(f"{group} ({len(members)}): " + ", ".join(f"{rule} {v:.3f}" for rule, v in means.items()))


if __name__ == "__main__":
    main()
