"""Measure how much the benchmark's encoding and decoding speeds vary when nothing but the run changes.

Each repeat is a new process that measures a few codecs on a few recordings with the procedure of elc.run (the same
chunks, and the faster of two runs of each chunk), in a shuffled order. deltazig-pr13 is measured under two names in
every repeat, so the difference between the two names is an error of the measurement. The repeats alternate between two
arrangements:

- "grouped": the recordings are shuffled, and the codecs are shuffled within each recording, so that the codecs of a
  recording are measured right after each other, as elc.run measures them.
- "mixed": all pairs of a recording and a codec are shuffled together, so that two codecs of a recording can be
  measured minutes apart.

Usage: DELTAZIG_LIBRARY=... python scripts/timing_variation.py [--repeats 16] [--recordings ID ...]
           [--codecs NAME ...] [--out results/timing_variation.csv]
       python scripts/timing_variation.py --summarize results/timing_variation.csv

The summary gives, for encoding and for decoding, the 50th and 95th percentile and the largest of the differences
between two measurements of the same thing: of the two names in the same repeat, and of the same name in two repeats.
"""
import argparse
import csv
import itertools
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-zad025-ap", "mohapatra-m489-ap", "steinmetz-motion2-np2-ap", "allen-vbn-1044385384-ap",
              "buzsaki-ms21-128", "ibl-cshl047-lf", "allen-vbn-1044385384-lf", "xiao-ephys77-lfp"]
CODECS = ["deltazig-pr13", "deltazig-pr13-prediction", "pcodec-12-cm"]
AGAIN = "deltazig-pr13 (again)"  # the second name of deltazig-pr13
FIELDS = ["repeat", "arrangement", "order", "recording", "codec", "raw_bytes", "compressed_bytes", "encode_s",
          "decode_s", "timestamp", "load_1min"]


def order_of(arrangement, recordings, names, rng):
    if arrangement == "mixed":
        pairs = list(itertools.product(recordings, names))
        return rng.sample(pairs, len(pairs))
    return [(r, c) for r in rng.sample(recordings, len(recordings)) for c in rng.sample(names, len(names))]


def measure(a):
    """One repeat, in this process."""
    from elc import codecs as codec_mod
    from elc import deltazig_c, manifest, run

    deltazig_c.versions()
    names = a.codecs + ([AGAIN] if "deltazig-pr13" in a.codecs else [])
    codecs = dict(zip(names, codec_mod.select(a.codecs + ["deltazig-pr13"] * (len(names) - len(a.codecs)))))
    recordings = {r.id: r for r in manifest.select(a.recordings)}
    arrangement = ("grouped", "mixed")[a.repeat % 2]
    with open(a.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        pairs = order_of(arrangement, a.recordings, names, random.Random(a.seed * 1000 + a.repeat))
        for order, (recording, name) in enumerate(pairs):
            rec = recordings[recording]
            raw = size = encode_s = decode_s = 0
            for path in rec.segment_paths():
                x = np.load(path)
                chunks, nbytes, enc, dec = run.run_chunked(codecs[name], x, rec.chunk_samples)
                raw += chunks * rec.chunk_samples * x.shape[1] * x.itemsize
                size += nbytes
                encode_s += enc
                decode_s += dec
            writer.writerow(dict(repeat=a.repeat, arrangement=arrangement, order=order, recording=recording, codec=name,
                                 raw_bytes=raw, compressed_bytes=size, encode_s=f"{encode_s:.6f}",
                                 decode_s=f"{decode_s:.6f}", timestamp=f"{time.time():.1f}",
                                 load_1min=f"{os.getloadavg()[0]:.2f}"))
            f.flush()


def describe(label, logs):
    """A line with the size of the differences, given as logarithms of ratios of two times."""
    if not logs:
        return
    percent = sorted(100 * (math.exp(abs(v)) - 1) for v in logs)
    q = statistics.quantiles(percent, n=20, method="inclusive") if len(percent) > 1 else percent * 19
    print(f"  {label:58s} {len(percent):6d} {statistics.median(percent):6.1f} {q[18]:6.1f} {percent[-1]:6.1f}")


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for key in ("encode_s", "decode_s"):
        t = {(int(r["repeat"]), r["recording"], r["codec"]): math.log(float(r[key])) for r in rows}
        arrangement = {int(r["repeat"]): r["arrangement"] for r in rows}
        recordings = list(dict.fromkeys(r["recording"] for r in rows))
        codecs = list(dict.fromkeys(r["codec"] for r in rows))
        print(f"\n{key}: differences between two measurements of the same thing, in percent"
              f"\n  {'':58s} {'pairs':>6s} {'50th':>6s} {'95th':>6s} {'max':>6s}")
        for which in ("grouped", "mixed"):
            repeats = [r for r in arrangement if arrangement[r] == which]
            describe(f"two names in one repeat, {which}",
                     [t[r, x, "deltazig-pr13"] - t[r, x, AGAIN] for r in repeats for x in recordings])
        pairs = list(itertools.combinations(arrangement, 2))
        for c in codecs:
            describe(f"{c}, two repeats", [t[a, x, c] - t[b, x, c] for a, b in pairs for x in recordings])
        for x in recordings:
            describe(f"{x}, all codecs, two repeats", [t[a, x, c] - t[b, x, c] for a, b in pairs for c in codecs])
        # The ratio of two codecs on one recording, measured in the same repeat, compared between repeats.
        for c, d in itertools.combinations([c for c in codecs if c != AGAIN], 2):
            describe(f"ratio {c} / {d}", [(t[a, x, c] - t[a, x, d]) - (t[b, x, c] - t[b, x, d])
                                          for a, b in pairs for x in recordings])
        ap = [x for x in recordings if x.endswith("-ap")]  # 23 MB chunks; those of the others are at most 5 MB
        for label, group in (("AP band", ap), ("others", [x for x in recordings if x not in ap])):
            describe(f"{label}, two names in one repeat",
                     [t[r, x, "deltazig-pr13"] - t[r, x, AGAIN] for r in arrangement for x in group])
            describe(f"{label}, all codecs, two repeats",
                     [t[a, x, c] - t[b, x, c] for a, b in pairs for x in group for c in codecs])
        middle = {(r, c): statistics.median(t[r, x, c] for x in recordings) for r in arrangement for c in codecs}
        describe(f"median over {len(recordings)} recordings, two repeats",
                 [middle[a, c] - middle[b, c] for a, b in pairs for c in codecs])
        mean = {(r, c): statistics.fmean(t[r, x, c] for x in recordings) for r in arrangement for c in codecs}
        describe(f"mean over {len(recordings)} recordings, two names in one repeat",
                 [mean[r, "deltazig-pr13"] - mean[r, AGAIN] for r in arrangement])
        describe(f"mean over {len(recordings)} recordings, two repeats",
                 [mean[a, c] - mean[b, c] for a, b in pairs for c in codecs])
        best = defaultdict(list)  # the shortest time of each three repeats in a row
        for first in range(0, len(arrangement) - 2, 3):
            for x, c in itertools.product(recordings, codecs):
                best[x, c].append(min(t[r, x, c] for r in range(first, first + 3)))
        describe("shortest of three repeats, against another three",
                 [v - w for vs in best.values() for v, w in itertools.combinations(vs, 2)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--repeat", type=int, help="measure only this repeat, and add its rows to --out")
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--codecs", nargs="*", default=CODECS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "timing_variation.csv")
    ap.add_argument("--summarize", type=Path)
    a = ap.parse_args(argv)
    if a.summarize:
        return summarize(a.summarize)
    if a.repeat is not None:
        return measure(a)
    with open(a.out, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    for repeat in range(a.repeats):
        subprocess.run([sys.executable, __file__, "--repeat", str(repeat), "--recordings", *a.recordings, "--codecs",
                        *a.codecs, "--seed", str(a.seed), "--out", str(a.out)], check=True)
        print(f"{time.strftime('%H:%M:%S')} repeat {repeat} done", flush=True)
    summarize(a.out)


if __name__ == "__main__":
    main()
