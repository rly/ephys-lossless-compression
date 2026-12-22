"""Measure the deltazig format on the LF band and the LFP with tiles longer than section 8 of its specification recommends.

In chunks of 4 and 10 seconds of the LF band and the LFP, the ratios of WavPack and muxpred rose with the chunk length
and that of deltazig did not (scripts/chunk_length.py), because the tiles of deltazig hold at most 2000 samples whatever
the chunk length. Here the segments of the recordings in the groups "Neuropixels LF band", "Neuropixels LF band,
rescaled" and "LFP, other probes" are cut into chunks of 1, 4 and 10 seconds, as in scripts/chunk_length.py, and each
chunk is encoded by the C library with the trials of the mode and of the split on the first tile and zstd level 1, as
in the deltazig-v0.1 configuration, with tiles of the recommended length, of 4000, 8000 and 16,000 samples (where the
chunk is longer), and of the whole chunk. Every chunk is decoded, compared with the original and timed as in
python -m elc.run.

Usage: python scripts/long_tiles.py [--recordings ID ...] [--out results/long_tiles.csv]

Writes one row per recording, chunk length and tile length, with the commit that the library was built from and the
version of libzstd, after each recording, and prints for each group and chunk length the harmonic mean of the ratios
and the median speeds.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import codecs, deltazig_c, manifest, run

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["Neuropixels LF band", "Neuropixels LF band, rescaled", "LFP, other probes"]
SECONDS = [1, 4, 10]
SAMPLES = [4000, 8000, 16000]
FIELDS = ["group", "recording", "seconds", "chunk_samples", "channels", "tiles", "tile_samples", "chunks", "raw_bytes",
          "compressed_bytes", "encode_s", "decode_s", "deltazig_commit", "libzstd"]


def tile_lengths(rows, channels, dtype):
    """(label, samples per tile) for chunks of rows samples: the recommended length, longer ones, the whole chunk."""
    recommended = deltazig_c.recommended_block_rows((rows, channels), dtype)
    out = [("recommended", recommended)]
    out += [(str(n), n) for n in SAMPLES if recommended < n < rows]
    if recommended < rows:
        out.append(("whole chunk", rows))
    return out


def codec(samples):
    return codecs.Codec(name=f"deltazig-v0.1-{samples}", family="deltazig", description="",
                        encode=lambda x: deltazig_c.encode(x, block_rows=samples), decode=deltazig_c.decode)


def measure(rec, library):
    segments = [np.load(p) for p in rec.segment_paths()]
    channels = segments[0].shape[1]
    totals = {}
    for x in segments:
        for seconds in SECONDS:
            rows = int(round(seconds * rec.rate))
            for label, samples in tile_lengths(rows, channels, x.dtype):
                n, nbytes, enc_s, dec_s = run.run_chunked(codec(samples), x, rows)
                t = totals.setdefault((seconds, label), dict(
                    group=rec.group, recording=rec.id, seconds=seconds, chunk_samples=rows, channels=channels,
                    tiles=label, tile_samples=samples, chunks=0, raw_bytes=0, compressed_bytes=0, encode_s=0.0,
                    decode_s=0.0, **library))
                t["chunks"] += n
                t["raw_bytes"] += n * rows * channels * x.dtype.itemsize
                t["compressed_bytes"] += nbytes
                t["encode_s"] += enc_s
                t["decode_s"] += dec_s
    out = list(totals.values())
    for r in out:
        print(f"{rec.id:26s} {r['seconds']:3d} s  {r['tiles']:12s} {r['tile_samples']:6d}  "
              f"ratio {r['raw_bytes'] / r['compressed_bytes']:6.3f}  enc {r['raw_bytes'] / r['encode_s'] / 1e6:7.0f}  "
              f"dec {r['raw_bytes'] / r['decode_s'] / 1e6:7.0f} MB/s", flush=True)
    return out


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["seconds"], r["tiles"])].append(r)
    for g in dict.fromkeys(r["group"] for r in rows):
        print(f"\n{g}")
        print(f"  {'seconds':>7s} {'tiles':12s} {'n':>3s} {'ratio':>7s} {'encode':>8s} {'decode':>8s}  "
              "(harmonic mean; median MB/s)")
        for s in SECONDS:
            for label in dict.fromkeys(r["tiles"] for r in rows if r["group"] == g and r["seconds"] == s):
                sel = by[(g, s, label)]
                ratio = statistics.harmonic_mean([r["raw_bytes"] / r["compressed_bytes"] for r in sel])
                enc = statistics.median(r["raw_bytes"] / r["encode_s"] / 1e6 for r in sel)
                dec = statistics.median(r["raw_bytes"] / r["decode_s"] / 1e6 for r in sel)
                print(f"  {s:7d} {label:12s} {len(sel):3d} {ratio:7.3f} {enc:8.0f} {dec:8.0f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all in the groups above)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "long_tiles.csv")
    args = ap.parse_args(argv)
    library = deltazig_c.versions()
    recs = [r for r in manifest.load() if (r.id in args.recordings if args.recordings else r.group in GROUPS)]
    rows = []
    for rec in recs:
        rows += measure(rec, library)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
