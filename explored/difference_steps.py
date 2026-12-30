"""Standard deviation of the differences between consecutive samples, in steps of the value grid, for the Neuropixels
2.0 recordings as acquired and for nolan-m25-np2, whose values are the converter's codes multiplied by a common step.

    python explored/difference_steps.py

Writes explored/results/difference_steps.csv: for each recording and segment, the step (the spacing of the distinct
values between the 10th and 90th percentiles of a channel, fitted by least squares, median over 24 channels) and the
median over all channels of the standard deviation of the differences, divided by the step. It reads the first two
seconds of each segment that python -m elc.extract writes.
"""
import csv
import statistics

import numpy as np

from elc import manifest

SECONDS = 2


def step(x):
    """Spacing of the distinct values of one channel between its 10th and 90th percentiles."""
    lo, hi = np.percentile(x, [10, 90])
    v = np.unique(x[(x >= lo) & (x <= hi)]).astype(float)
    return float(np.polyfit(np.arange(v.size), v, 1)[0])


def main():
    out = manifest.REPO / "explored" / "results" / "difference_steps.csv"
    rows = []
    for r in manifest.load():
        if r.group != "Neuropixels 2.0" and r.id != "nolan-m25-np2":
            continue
        for f in sorted((manifest.data_dir() / "segments" / r.id).glob("p*.npy")):
            x = np.load(f, mmap_mode="r")[:int(SECONDS * r.rate)]
            s = statistics.median(step(x[:, c]) for c in range(0, x.shape[1], x.shape[1] // 24))
            sd = float(np.median(np.diff(np.asarray(x, dtype=np.int32), axis=0).std(axis=0)))
            rows.append(dict(recording=r.id, segment=f.stem, step=round(s, 3), diff_std_steps=round(sd / s, 2)))
            print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
