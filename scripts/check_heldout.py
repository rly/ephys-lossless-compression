"""Read the segments of heldout_datasets.toml and compare them with results/heldout_segments.csv.

    python scripts/check_heldout.py [--record] [recording ids ...]

Each segment is streamed from its archive, described and dropped. Nothing is compressed. A difference from the record,
which includes the SHA-256 of the values, is an error. With --record, the rows are written to the record instead.

`step` is the median distance between neighboring values that occur in a channel, `absent` the share of the integers that
never occur there, both between the 2nd and 98th percentiles and as the median over the channels. `zero_median` is the
share of the samples at which the median of the channels is 0, which is near 1 after common median referencing.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from elc import extract, manifest

MANIFEST = manifest.REPO / "heldout_datasets.toml"
RECORD = manifest.REPO / "results" / "heldout_segments.csv"
COLUMNS = ["recording", "position", "start", "recording_samples", "samples", "channels", "min", "max",
           "constant_channels", "step", "absent", "zero_median", "sha256"]


def describe(x):
    steps, absent = [], []
    for channel in x.T:
        values = np.flatnonzero(np.bincount(channel.astype(np.int32) + 32768, minlength=65536)) - 32768
        low, high = np.percentile(channel, [2, 98])
        values = values[(values >= low) & (values <= high)]
        if len(values) > 1:
            steps.append(np.median(np.diff(values)))
            absent.append(1 - len(values) / (values[-1] - values[0] + 1))
    return dict(samples=x.shape[0], channels=x.shape[1], min=x.min(), max=x.max(),
                constant_channels=int((x.min(0) == x.max(0)).sum()),
                step=f"{np.median(steps):g}" if steps else "", absent=f"{np.median(absent):.4f}" if absent else "",
                zero_median=f"{np.mean(np.median(x[::10], axis=1) == 0):.3f}", sha256=extract.sha256(x))


def read(rec):
    rows = []
    for position, start, shape, x, _ in extract.SOURCES[rec.source](rec):
        x = np.ascontiguousarray(x, dtype=np.int16)
        row = dict(recording=rec.id, position=position, start=start, recording_samples=shape[0], **describe(x))
        rows.append({k: str(v) for k, v in row.items()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--record", action="store_true", help="write the record instead of comparing with it")
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    recordings = {r.id: r for r in manifest.load(MANIFEST)}
    known = {}
    if RECORD.exists():
        with open(RECORD, newline="") as f:
            for row in csv.DictReader(f):
                known.setdefault(row["recording"], []).append(row)
    failed = []
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(read, recordings[i]): i for i in a.ids or recordings}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                rows = job.result()
            except Exception as e:  # noqa: BLE001  (report and continue with the other recordings)
                print(f"{name}: FAILED: {type(e).__name__}: {e}", flush=True)
                failed.append(name)
                continue
            if a.record:
                known[name] = rows
                with open(RECORD, "w", newline="") as f:
                    writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(row for i in recordings for row in known.get(i, []))
            elif rows != known.get(name):
                failed.append(name)
                print(f"{name}: differs from the record", flush=True)
                continue
            print(f"{name}: {len(rows)} segments", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
