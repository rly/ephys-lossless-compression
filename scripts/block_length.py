"""Measure deltazig's compression ratio and speed as a function of the length of its blocks.

Every block spans all channels of the chunk, and its length is set either as a number of samples, as a target size
in bytes, from which the number of samples is the target divided by the bytes in one sample of all channels, or by
blosc2_deltazig.time_blocks (the largest divisor of the chunk length up to 2000 samples, or nearly equal blocks if
that divisor is short). Blosc2 extends a chunk to a whole number of blocks, and padded_rows is the number of rows
by which each chunk was extended. The filter uses its time difference alone, followed by a byte shuffle and zstd level 1, as in the benchmark's deltazig
configuration. Each recording's segments are cut into the benchmark's chunks, and every chunk is encoded, decoded,
compared with the original and timed as in python -m elc.run. All lengths are measured once in each of three rounds,
and the fastest encoding and decoding totals of each length are kept, so that slow periods of the machine affect all
lengths alike.

Usage: python scripts/block_length.py [--recordings ID ...] [--out results/block_length.csv]

Writes one row per recording and block length, and prints for each group the harmonic mean of the ratios and the
median speeds.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import blosc2_deltazig as bd
import numpy as np

from elc import codecs, manifest, run

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [250, 500, 1000, 2000, 4000, 8000]
BYTES = [2**18, 2**20, 2**22]
ROUNDS = 3
FIELDS = ["group", "recording", "length", "block_samples", "block_bytes", "padded_rows", "channels", "chunks",
          "raw_bytes", "compressed_bytes", "encode_s", "decode_s"]


def lengths(chunk_rows, channels):
    """(label, samples per block) for every length measured on chunks of chunk_rows samples."""
    out = [(f"{n} samples", min(n, chunk_rows)) for n in SAMPLES]
    out.append(("whole chunk", chunk_rows))
    out += [(f"{b // 1024} KiB", max(1, min(chunk_rows, b // (2 * channels)))) for b in BYTES]
    out.append(("time_blocks", bd.time_blocks((chunk_rows, channels))[0]))
    return out


def codec(samples):
    return codecs.blosc2_codec(f"deltazig-{samples}", "", (codecs.F.DELTAZIG, codecs.F.SHUFFLE), 1,
                               lambda shape: (min(samples, shape[0]), shape[1]), family="deltazig")


def measure(rec):
    rows = rec.chunk_samples
    segments = [np.load(p) for p in rec.segment_paths()]
    channels = segments[0].shape[1]
    best = {}
    for _ in range(ROUNDS):
        for label, samples in lengths(rows, channels):
            c = codec(samples)
            total = dict(chunks=0, raw_bytes=0, compressed_bytes=0, encode_s=0.0, decode_s=0.0)
            for x in segments:
                n, nbytes, enc_s, dec_s = run.run_chunked(c, x, rows)
                total["chunks"] += n
                total["raw_bytes"] += n * rows * channels * x.dtype.itemsize
                total["compressed_bytes"] += nbytes
                total["encode_s"] += enc_s
                total["decode_s"] += dec_s
            if label in best:
                for k in ("encode_s", "decode_s"):
                    total[k] = min(total[k], best[label][k])
            best[label] = dict(group=rec.group, recording=rec.id, length=label, block_samples=samples,
                               block_bytes=samples * channels * 2, padded_rows=-rows % samples, channels=channels,
                               **total)
    out = list(best.values())
    for r in out:
        label, samples = r["length"], r["block_samples"]
        print(f"{rec.id:26s} {label:12s} {samples:6d} samples  ratio {r['raw_bytes'] / r['compressed_bytes']:6.3f}  "
              f"enc {r['raw_bytes'] / r['encode_s'] / 1e6:7.0f}  dec {r['raw_bytes'] / r['decode_s'] / 1e6:7.0f} MB/s",
              flush=True)
    return out


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["length"])].append(r)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    labels = list(dict.fromkeys(r["length"] for r in rows))
    for g in groups:
        print(f"\n{g}")
        print(f"  {'block length':12s} {'ratio':>7s} {'encode':>8s} {'decode':>8s}  (harmonic mean; median MB/s)")
        for label in labels:
            sel = by[(g, label)]
            ratio = statistics.harmonic_mean([r["raw_bytes"] / r["compressed_bytes"] for r in sel])
            enc = statistics.median(r["raw_bytes"] / r["encode_s"] / 1e6 for r in sel)
            dec = statistics.median(r["raw_bytes"] / r["decode_s"] / 1e6 for r in sel)
            print(f"  {label:12s} {ratio:7.3f} {enc:8.0f} {dec:8.0f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "block_length.csv")
    args = ap.parse_args(argv)
    recs = [r for r in manifest.load() if args.recordings is None or r.id in args.recordings]
    rows = [row for rec in recs for row in measure(rec)]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
