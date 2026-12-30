"""Measure the speed of deltazig with column groups against tiles of all channels, with the configurations timed in turn.

Table 12 of the draft compares deltazig with column groups of 64, 16 and 1 channel, through a build of the deltazig
column-groups branch, with tiles of all channels from deltazig-v0.1-nosplit, through a build of the main branch, in a
separate run. Speeds measured in separate runs can differ by about 10% on the same data (scripts/split_timing.py).
Here all four configurations are run through the column-groups library, in which a group of all channels (G = C) is
the format with one column group, with the trial of the mode on the first tile of each chunk and without the split,
which the branch does not have. Every chunk of every segment is encoded and decoded with each configuration in turn,
as in python -m elc.run (the faster of two runs of each, compared with the original), and the configuration that goes
first rotates from one chunk to the next, so all four are measured in the same conditions.

Usage: DELTAZIG_LIBRARY=<column-groups build> python scripts/group_timing.py [--recordings ID ...]
           [--out results/group_timing.csv]

Writes one row per recording and configuration, with the commit that the deltazig library was built from and the
version of libzstd, and prints for each group the harmonic mean ratio and the median decoding speed of each
configuration, and the median of the ratios of each recording's decoding speed to that with tiles of all channels.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import codecs, deltazig_c, manifest, run

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["Neuropixels 1.0 AP band", "Neuropixels 2.0", "Neuropixels LF band", "Wideband, other probes",
          "Neuropixels 1.0 AP band, rescaled", "Neuropixels 2.0, rescaled"]
WIDTHS = [0, 64, 16, 1]  # 0: one group of all channels
FIELDS = ["group", "recording", "group_columns", "chunks", "raw_bytes", "compressed_bytes", "encode_s", "decode_s",
          "deltazig_commit", "libzstd"]


def encoder(k):
    return lambda x: deltazig_c.encode(x, group_columns=min(k, x.shape[1]) if k else 0)


def measure(rec, library):
    totals = {k: dict(group=rec.group, recording=rec.id, group_columns=k or "all", chunks=0, raw_bytes=0,
                      compressed_bytes=0, encode_s=0.0, decode_s=0.0, **library) for k in WIDTHS}
    rows = rec.chunk_samples
    i = 0
    for path in rec.segment_paths():
        x = np.load(path)
        for j in range(x.shape[0] // rows):
            c = np.ascontiguousarray(x[j * rows:(j + 1) * rows])
            order = WIDTHS[i % len(WIDTHS):] + WIDTHS[:i % len(WIDTHS)]
            i += 1
            for k in order:
                b, te = run.timed(encoder(k), c)
                y, td = run.timed(deltazig_c.decode, b, c.shape, c.dtype)
                if not np.array_equal(y, c):
                    raise AssertionError(f"group_columns {k}: chunk {j} of {path.name} differs after decoding")
                t = totals[k]
                t["chunks"] += 1
                t["raw_bytes"] += c.nbytes
                t["compressed_bytes"] += len(b)
                t["encode_s"] += te
                t["decode_s"] += td
    out = list(totals.values())
    for r in out:
        print(f"{rec.id:26s} {str(r['group_columns']):>4s} ratio {r['raw_bytes'] / r['compressed_bytes']:6.3f}  "
              f"enc {r['raw_bytes'] / r['encode_s'] / 1e6:7.0f}  dec {r['raw_bytes'] / r['decode_s'] / 1e6:7.0f} MB/s",
              flush=True)
    return out


def summarize(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["group"], r["recording"])][r["group_columns"]] = r
    print(f"\n{'group':32s} {'columns':>7s} {'n':>3s} {'ratio':>7s} {'decode':>7s} {'relative':>8s}  "
          "(harmonic mean ratio; median MB/s; median of decoding speed / that of all channels)")
    for g in GROUPS:
        recs = [v for (gg, _), v in by.items() if gg == g]
        if not recs:
            continue
        for k in [w or "all" for w in WIDTHS]:
            ratio = statistics.harmonic_mean([v[k]["raw_bytes"] / v[k]["compressed_bytes"] for v in recs])
            dec = statistics.median(v[k]["raw_bytes"] / v[k]["decode_s"] / 1e6 for v in recs)
            rel = statistics.median(v["all"]["decode_s"] / v[k]["decode_s"] for v in recs)
            print(f"{g:32s} {str(k):>7s} {len(recs):3d} {ratio:7.3f} {dec:7.0f} {rel:8.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all in the groups above)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "group_timing.csv")
    args = ap.parse_args(argv)
    if not deltazig_c.supports_column_groups():
        raise SystemExit(f"the library at {deltazig_c.library_path()} has no column groups; set DELTAZIG_LIBRARY to "
                         "a build of the deltazig column-groups branch")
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
