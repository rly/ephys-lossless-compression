"""Measure the speed of deltazig-v0.1 against deltazig-v0.1-nosplit, with the two configurations timed alternately.

The two configurations differ only in the split of section 8 of the deltazig specification: deltazig-v0.1 uses the
rule for the split with the trial on the first tile of each chunk, and deltazig-v0.1-nosplit uses s = 0 in every tile.
In the benchmark at commit 81f56a0, the two were measured in separate runs of python -m elc.run, and on the
AP-band recordings of Neuropixels 1.0 probes, where they wrote the same bytes, deltazig-v0.1-nosplit was decoded 8% to
14% faster in every recording. Speeds measured in separate runs can differ because the state of the computer (its temperature, its
power settings, and the other work in the run) differs between them. Here every chunk
of every segment is encoded and decoded with both configurations in turn, as in python -m elc.run (the faster of two
runs of each, compared with the original), and the configuration that goes first alternates from one chunk to the
next, so both are measured in the same conditions. On recordings where the rule leaves every tile with s = 0, the two
configurations write the same bytes, so their decoding speeds are equal and any difference measures the noise of the
method. Their encoding speeds then differ by the cost of the trial alone: the rule is computed on the first tile of
each chunk, and the tile is transformed again when the trial of the mode chose mode 0.

Usage: python scripts/split_timing.py [--recordings ID ...] [--out results/split_timing.csv]

Writes one row per recording and configuration, with whether the two configurations wrote the same bytes, the commit
that the deltazig library was built from and the version of libzstd, and prints for each group the median ratio of
the speeds of deltazig-v0.1 to those of deltazig-v0.1-nosplit.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import codecs, deltazig_c, manifest, run

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["deltazig-v0.1", "deltazig-v0.1-nosplit"]
FIELDS = ["group", "recording", "codec", "chunks", "raw_bytes", "compressed_bytes", "same_bytes", "encode_s",
          "decode_s", "deltazig_commit", "libzstd"]


def measure(rec, selected, library):
    totals = {c.name: dict(group=rec.group, recording=rec.id, codec=c.name, chunks=0, raw_bytes=0, compressed_bytes=0,
                           encode_s=0.0, decode_s=0.0, **library) for c in selected}
    same = True
    rows = rec.chunk_samples
    k = 0
    for path in rec.segment_paths():
        x = np.load(path)
        if not all(c.applies(rec, (rows, x.shape[1])) for c in selected):
            return []
        for i in range(x.shape[0] // rows):
            c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
            order = selected if k % 2 == 0 else selected[::-1]
            k += 1
            encoded = {}
            for codec in order:
                b, te = run.timed(codec.encode, c)
                y, td = run.timed(codec.decode, b, c.shape, c.dtype)
                if not np.array_equal(y, c):
                    raise AssertionError(f"{codec.name}: chunk {i} of {path.name} differs after decoding")
                encoded[codec.name] = b
                t = totals[codec.name]
                t["chunks"] += 1
                t["raw_bytes"] += c.nbytes
                t["compressed_bytes"] += len(b)
                t["encode_s"] += te
                t["decode_s"] += td
            same = same and bytes(encoded[NAMES[0]]) == bytes(encoded[NAMES[1]])
    out = list(totals.values())
    for r in out:
        r["same_bytes"] = same
        print(f"{rec.id:26s} {r['codec']:24s} ratio {r['raw_bytes'] / r['compressed_bytes']:6.3f}  "
              f"enc {r['raw_bytes'] / r['encode_s'] / 1e6:7.0f}  dec {r['raw_bytes'] / r['decode_s'] / 1e6:7.0f} MB/s"
              f"  same bytes {same}", flush=True)
    return out


def summarize(rows):
    by = {(r["recording"], r["codec"]): r for r in rows}
    groups = defaultdict(list)
    for rec in dict.fromkeys(r["recording"] for r in rows):
        a, b = by[(rec, NAMES[0])], by[(rec, NAMES[1])]
        groups[a["group"]].append((b["encode_s"] / a["encode_s"],
                                   b["decode_s"] / a["decode_s"], a["same_bytes"]))
    print(f"\n{'group':34s} {'n':>3s} {'same':>4s} {'encode':>7s} {'decode':>7s}  "
          f"(median speed of {NAMES[0]} / {NAMES[1]})")
    for g, v in groups.items():
        print(f"{g:34s} {len(v):3d} {sum(s for _, _, s in v):4d} {statistics.median(e for e, _, _ in v):7.3f} "
              f"{statistics.median(d for _, d, _ in v):7.3f}")
    for same in (True, False):
        v = [x for g in groups.values() for x in g if x[2] == same]
        if v:
            print(f"{'all with same bytes' if same else 'all with different bytes':34s} {len(v):3d} {'':4s} "
                  f"{statistics.median(e for e, _, _ in v):7.3f} {statistics.median(d for _, d, _ in v):7.3f}"
                  f"  (range of decode {min(d for _, d, _ in v):.3f} to {max(d for _, d, _ in v):.3f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "split_timing.csv")
    args = ap.parse_args(argv)
    selected = codecs.select(NAMES)
    library = deltazig_c.versions()
    rows = []
    for rec in manifest.select(args.recordings):
        rows += measure(rec, selected, library)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
