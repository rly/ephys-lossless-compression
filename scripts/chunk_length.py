"""Measure the compression ratio and speed of every codec on the LF band and the LFP as a function of chunk length.

In the benchmark, every chunk holds one second of data, which for the Neuropixels LF band (384 channels at 2500 Hz)
is 1.9 MB and for the downsampled LFP of other probes 0.06 to 0.32 MB, against 23 MB for the AP band. Here the
segments of the recordings in the groups "Neuropixels LF band", "Neuropixels LF band, rescaled" and "LFP, other probes"
(20 seconds each) are cut into chunks of 1, 4 and 10 seconds, and every chunk is encoded, decoded, compared with the
original and timed as in python -m elc.run, with the codecs that a run with no --codecs selects. mtscomp is left out
because it cuts each segment into one-second chunks itself. Samples after the last whole chunk of a segment are not
used, so with chunks of 4 seconds and segments of 20 seconds, all samples are used, and with chunks of 10 seconds, two
chunks are used.

Usage: python scripts/chunk_length.py [--recordings ID ...] [--out results/chunk_length.csv]

Writes one row per recording, chunk length and codec, with the commit that the deltazig library was built from and
the version of libzstd, after each recording, and prints for each group and chunk length the harmonic mean of the
ratios and the median speeds.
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
FIELDS = ["group", "recording", "seconds", "chunk_samples", "channels", "codec", "chunks", "raw_bytes",
          "compressed_bytes", "encode_s", "decode_s", "deltazig_commit", "libzstd"]


def measure(rec, selected, library):
    segments = [np.load(p) for p in rec.segment_paths()]
    channels = segments[0].shape[1]
    totals = {}
    for x in segments:
        for seconds in SECONDS:
            rows = int(round(seconds * rec.rate))
            for codec in selected:
                if not codec.applies(rec, (rows, channels)):
                    continue
                n, nbytes, enc_s, dec_s = run.run_chunked(codec, x, rows)
                t = totals.setdefault((seconds, codec.name), dict(
                    group=rec.group, recording=rec.id, seconds=seconds, chunk_samples=rows, channels=channels,
                    codec=codec.name, chunks=0, raw_bytes=0, compressed_bytes=0, encode_s=0.0, decode_s=0.0,
                    **library))
                t["chunks"] += n
                t["raw_bytes"] += n * rows * channels * x.dtype.itemsize
                t["compressed_bytes"] += nbytes
                t["encode_s"] += enc_s
                t["decode_s"] += dec_s
    out = list(totals.values())
    for r in out:
        print(f"{rec.id:26s} {r['seconds']:3d} s  {r['codec']:28s} ratio {r['raw_bytes'] / r['compressed_bytes']:6.3f}  "
              f"enc {r['raw_bytes'] / r['encode_s'] / 1e6:7.0f}  dec {r['raw_bytes'] / r['decode_s'] / 1e6:7.0f} MB/s",
              flush=True)
    return out


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["codec"], r["seconds"])].append(r)
    for g in dict.fromkeys(r["group"] for r in rows):
        print(f"\n{g}")
        print(f"  {'codec':28s} {'seconds':>7s} {'n':>3s} {'ratio':>7s} {'encode':>8s} {'decode':>8s}  "
              "(harmonic mean; median MB/s)")
        for c in dict.fromkeys(r["codec"] for r in rows if r["group"] == g):
            for s in SECONDS:
                sel = by[(g, c, s)]
                if not sel:
                    continue
                ratio = statistics.harmonic_mean([r["raw_bytes"] / r["compressed_bytes"] for r in sel])
                enc = statistics.median(r["raw_bytes"] / r["encode_s"] / 1e6 for r in sel)
                dec = statistics.median(r["raw_bytes"] / r["decode_s"] / 1e6 for r in sel)
                print(f"  {c:28s} {s:7d} {len(sel):3d} {ratio:7.3f} {enc:8.0f} {dec:8.0f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all in the groups above)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "chunk_length.csv")
    args = ap.parse_args(argv)
    selected = [c for c in codecs.select() if c.run_segment is None]
    library = deltazig_c.versions()
    recs = [r for r in manifest.load()
            if (r.id in args.recordings if args.recordings else r.group in GROUPS)]
    rows = []
    for rec in recs:
        rows += measure(rec, selected, library)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
