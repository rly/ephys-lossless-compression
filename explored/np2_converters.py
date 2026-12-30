"""Tell 12-bit from 14-bit Neuropixels 2.0 probes by their codes, in the raw recordings of the benchmark.

    python explored/np2_converters.py

Writes explored/results/np2_converters.csv, with one row for each raw Neuropixels 2.0 recording:

- the lowest and highest value over its three segments of the standard deviation of the differences between
  consecutive samples (median over channels), in codes and in µV. One code is 1.24 V / 2^12 / 100 = 3.027 µV for the
  12-bit probes and 1 V / 2^14 / 80 = 0.763 µV for the 14-bit probes.
- the codes from -140 to 140 that occur less than half as often as their neighbors, over all channels. A converter
  whose steps are not all equally wide produces some codes more rarely than others, and the pattern depends on its
  design and not on the signal.

It reads the first five seconds of each segment that python -m elc.extract writes. notebooks/open_ephys_np2_scale.ipynb
uses the results.
"""
import csv

import numpy as np

from elc import manifest

SECONDS = 5
SPAN = 140  # codes on either side of 0
MICROVOLTS = {12: 1.24e6 / 2**12 / 100, 14: 1e6 / 2**14 / 80}


def bits(probe):
    """Bits of the converter: test-phase probes (part numbers PRB2...) have 14, NP2013 and NP2014 have 12."""
    if "PRB2" in probe:
        return 14
    if "NP2013" in probe or "NP2014" in probe:
        return 12
    raise ValueError(f"converter of {probe} not known")


def histogram(codes):
    """Counts of the codes from -SPAN - 4 to SPAN + 4."""
    m = SPAN + 4
    x = np.asarray(codes).ravel().astype(np.int64)
    return np.bincount(x[np.abs(x) <= m] + m, minlength=2 * m + 1)


def rare_codes(counts):
    """The codes from -SPAN to SPAN that occur less than half as often as the mean of the codes 2, 3 and 4 away."""
    near = sum(np.roll(counts, s) for s in (-4, -3, -2, 2, 3, 4)) / 6
    codes = np.arange(-SPAN - 4, SPAN + 5)
    if near[4:-4].min() < 1000:
        raise ValueError("too few samples to tell which codes are rare")
    return [int(c) for c in codes[4:-4][(counts < near / 2)[4:-4]]]


def diff_std(codes):
    """Standard deviation of the differences between consecutive samples, median over channels."""
    return float(np.median(np.diff(np.asarray(codes, dtype=np.int32), axis=0).std(axis=0)))


def main():
    out = manifest.REPO / "explored" / "results" / "np2_converters.csv"
    rows = []
    for r in manifest.load():
        if r.group != "Neuropixels 2.0":
            continue
        b, sd, counts = bits(r.probe), [], 0
        for path in r.segment_paths():
            x = np.load(path, mmap_mode="r")[:int(SECONDS * r.rate)]
            sd.append(diff_std(x))
            counts = counts + histogram(x)
        rare = rare_codes(counts)
        rows.append(dict(recording=r.id, bits=b, diff_std_codes_min=round(min(sd), 2), diff_std_codes_max=round(max(sd), 2),
                         diff_std_uv_min=round(min(sd) * MICROVOLTS[b], 2), diff_std_uv_max=round(max(sd) * MICROVOLTS[b], 2),
                         rare_codes=len(rare), rare=" ".join(map(str, rare))))
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
