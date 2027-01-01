"""Compression ratios of two builds of the deltazig C library on every segment of the benchmark.

Each segment is cut into the benchmark's chunks. Every chunk is encoded by the base build, by the new build with
its value maps and predictor, and by the new build without its predictor (the default of the library since commit
64ea12f), and is decoded and compared with the input. A
segment that `python -m elc.extract` has saved is read from data/. Any other is streamed from its archive, kept in
memory only, and dropped. The sizes for pcodec are the published ones in results/raw.

Usage: python scripts/library_ratios.py BASE_LIBRARY NEW_LIBRARY [--recordings ID ...]
           [--out results/library_ratios.csv]
       python scripts/library_ratios.py --summarize results/library_ratios.csv

Writes one row per segment, with the commit that each library was built from. Segments that the output already has from
the same commits are not run again, so an interrupted run can be continued. --summarize prints the harmonic mean ratio
of each group of recordings, and the recordings and segments that got worse than with the base build or pcodec.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from elc import manifest
from elc.deltazig_library import OFF, Library
from elc.extract import segments

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["group", "recording", "position", "raw_bytes", "base_commit", "new_commit", "libzstd", "base_bytes",
          "new_bytes", "no_predictor_bytes", "pcodec12_bytes"]
SIZES = FIELDS[-4:]


def published(rec):
    """The bytes of pcodec 12 for each position of a recording."""
    path = ROOT / "results" / "raw" / f"{rec.id}.json"
    if not path.exists():
        return {}
    return {r["position"]: r["compressed_bytes"] for r in json.loads(path.read_text())["rows"]
            if r["codec"] == "pcodec-12-cm"}


def encoded_size(library, x, rows):
    """The total size of a segment's chunks, each of which is decoded and compared."""
    total = 0
    for i in range(0, len(x), rows):
        chunk = np.ascontiguousarray(x[i:i + rows])
        encoded = library.encode(chunk)
        if not np.array_equal(library.decode(encoded, np.empty_like(chunk)), chunk):
            raise AssertionError(f"the chunk at row {i} differs after decoding")
        total += len(encoded)
    return total


def table_group(rec):
    """The groups of the table in deltazig's DECISIONS.md, which separate Neuropixels 2.0 probes by their converter."""
    if rec.group in ("Not as acquired", "Single channels (benchcompress)", "LFP, other probes", "Wideband, other probes"):
        return rec.group
    if "LF band" in rec.group:
        return "Neuropixels LF band"
    if "2.0" in rec.probe:
        if "(NP20" in rec.probe:  # NP2004, NP2013, NP2014 and NP2020 have 12 bits, and the earlier probes 14
            return "Neuropixels 2.0, 12-bit"
        return "Neuropixels 2.0, 14-bit, " + ("rescaled" if "rescaled" in rec.group else "as acquired")
    return "Neuropixels 1.0 AP band" if "1.0" in rec.probe else "Other Neuropixels AP band"


def summarize(rows):
    by_recording = defaultdict(list)
    for r in rows:
        by_recording[r["recording"]].append(r)
    recordings = {rec.id: rec for rec in manifest.load()}
    ratios, groups = {}, defaultdict(list)
    for name, rs in by_recording.items():
        raw = sum(int(r["raw_bytes"]) for r in rs)
        ratios[name] = [raw / sum(int(r[s]) for r in rs) if all(r[s] for r in rs) else np.nan for s in SIZES]
        groups[table_group(recordings[name])].append(name)
    groups = dict(sorted(groups.items())) | {"All": list(ratios)}
    print(f"{'harmonic mean ratios':36s}{'n':>4s}{'base':>8s}{'new':>8s}{'no pred':>8s}{'pcodec12':>9s}")
    for group, names in groups.items():
        base, new, plain, pcodec = len(names) / np.sum(1 / np.array([ratios[n] for n in names]), axis=0)
        print(f"{group:36s}{len(names):4d}{base:8.3f}{new:8.3f}{plain:8.3f}{pcodec:9.3f}")
    print("\nsegments with a lower ratio than with the base build:")
    for r in rows:
        if int(r["new_bytes"]) > int(r["base_bytes"]):
            print(f"  {r['recording']} {r['position']}  {int(r['base_bytes']) / int(r['new_bytes']) - 1:+.3%}")
    print("recordings with a lower ratio than with pcodec 12:")
    for name, (base, new, _, pcodec) in ratios.items():
        if new < pcodec:
            print(f"  {name:28s} {new:.3f} against {pcodec:.3f} ({new / pcodec - 1:+.1%}), base {base:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_library", type=Path, nargs="?")
    ap.add_argument("new_library", type=Path, nargs="?")
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "library_ratios.csv")
    ap.add_argument("--summarize", type=Path, nargs="+", metavar="CSV", help="print the tables of these files and stop")
    args = ap.parse_args(argv)
    if args.summarize:
        summarize([r for path in args.summarize for r in csv.DictReader(open(path, newline=""))])
        return
    if args.new_library is None:
        ap.error("BASE_LIBRARY and NEW_LIBRARY are required")
    base, new = Library(args.base_library), Library(args.new_library)
    libraries = [base, new, Library(args.new_library, predictor=OFF)]
    rows = list(csv.DictReader(open(args.out, newline=""))) if args.out.exists() else []
    done = {(r["recording"], float(r["position"])) for r in rows
            if (r["base_commit"], r["new_commit"]) == (base.commit, new.commit)}
    failed = []
    for rec in manifest.select(args.recordings):
        if all((rec.id, p) in done for p in rec.positions):
            continue
        pcodec = published(rec)
        try:
            for position, x in segments(rec):
                if (rec.id, position) in done:
                    continue
                x = x[:len(x) // rec.chunk_samples * rec.chunk_samples]  # whole chunks, as in elc.run
                sizes = [encoded_size(library, x, rec.chunk_samples) for library in libraries]
                rows.append(dict(zip(FIELDS, [rec.group, rec.id, position, x.nbytes, base.commit, new.commit,
                                              new.libzstd, *sizes, pcodec.get(position, "")])))
                with open(args.out, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)
                print(f"{rec.id:28s} {position}  " + "  ".join(f"{x.nbytes / s:.3f}" for s in sizes), flush=True)
        except Exception as e:  # noqa: BLE001  (report and continue with the other recordings)
            print(f"{rec.id}: FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            failed.append(rec.id)
    summarize(rows)
    if failed:
        sys.exit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
