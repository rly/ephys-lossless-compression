"""Subtract a reference shared by channels from deltazig's time differences, before zigzag, shuffle and zstd.

Every one-second chunk of each segment is differenced along time, a reference is subtracted from each channel's
differences, and the result is zigzagged and compressed as deltazig would compress it in Blosc2 (blocks of 2000 rows,
the high and low bytes of each block as two zstd level 1 streams, which gives the same sizes as deltazig in Blosc2).
References that a decoder cannot compute from the data it has already decoded (a mean or median of the same row)
are compressed in the same way and counted. The references are:

- median and mean: the median or rounded mean of the row, stored;
- channel 191: the differences of channel 191, the reference site of a Neuropixels 1.0 probe, which is not stored
  itself;
- neighbor: the channel two places back (the same column of a Neuropixels probe);
- gain x mean: the stored mean of the row, scaled by a gain for each channel (a multiple of 1/64, fit by least
  squares on the chunk and stored);
- slot mean and gain x slot mean: as above for each of the 12 groups of 32 channels that a Neuropixels 1.0 probe
  samples at the same moment, channel j being in group (j mod 24) // 2;
- running mean and running slot mean: the truncated mean of the differences before it in the row (or in its group),
  which a decoder can compute, so nothing is stored.

Usage: python explored/common_reference.py [recording ID ...] [--out explored/results/common_reference.csv]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from numcodecs import Zstd

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["dwiel-np07-ap", "ibl-cshl047-ap", "ibl-zad025-ap", "jazayeri-perle-ap", "lemerre-147463-ap",
           "ibl-cshl047-lf", "buzsaki-cgm32-128", "frank-wilbur-512", "xiao-ephys77-32"]
Z = Zstd(level=1)
SLOT = (np.arange(384) % 24) // 2


def size(u, rows=2000):
    n = 0
    for i in range(0, len(u), rows):
        b = np.ascontiguousarray(u[i:i + rows]).view(np.uint8).reshape(-1, 2)
        n += len(Z.encode(np.ascontiguousarray(b[:, 0]))) + len(Z.encode(np.ascontiguousarray(b[:, 1])))
    return n


def zz(e):
    e = np.asarray(e).astype(np.int16).astype(np.int32)
    return ((e << 1) ^ (e >> 15)).astype(np.uint16)


def gained(d, m, groups):
    out = d.copy()
    for c in range(d.shape[1]):
        mc = m[:, groups[c]]
        g = np.round(64 * (mc @ d[:, c]) / max(1, mc @ mc)) / 64
        out[:, c] = d[:, c] - np.round(g * mc).astype(np.int64)
    return out


def running(d):
    P = np.cumsum(d, axis=1) - d
    k = np.arange(d.shape[1])
    out = d.copy()
    out[:, 1:] -= np.trunc(P[:, 1:] / k[1:]).astype(np.int64)
    return out


def variants(d):
    n = d.shape[1]
    med = np.median(d, axis=1, keepdims=True).astype(np.int64)
    mean = np.round(d.mean(axis=1, keepdims=True)).astype(np.int64)
    v = {"none": (d, 0), "median": (d - med, size(zz(med))), "mean": (d - mean, size(zz(mean))),
         "neighbor": (np.hstack([d[:, :2], d[:, 2:] - d[:, :-2]]), 0),
         "gain x mean": (gained(d, mean, np.zeros(n, int)), 2 * n + size(zz(mean))),
         "running mean": (running(d), 0)}
    if n == 384:
        sm = np.stack([np.round(d[:, SLOT == k].mean(1)) for k in range(12)], 1).astype(np.int64)
        v["channel 191"] = (np.delete(d - d[:, 191:192], 191, 1), size(zz(d[:, 191:192])))
        v["slot mean"] = (d - sm[:, SLOT], size(zz(sm)))
        v["gain x slot mean"] = (gained(d, sm, SLOT), 2 * n + size(zz(sm)))
        rs = d.copy()
        for k in range(12):
            rs[:, SLOT == k] = running(d[:, SLOT == k])
        v["running slot mean"] = (rs, 0)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="*", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "common_reference.csv")
    a = ap.parse_args()
    recs = {r.id: r for r in manifest.load()}
    out = []
    for rid in a.recordings:
        r = recs[rid]
        raw, sizes = 0, {}
        for p in r.segment_paths():
            x = np.load(p)
            for i in range(0, len(x) - r.chunk_samples + 1, r.chunk_samples):
                c = x[i:i + r.chunk_samples].astype(np.int64)
                d = np.diff(c, axis=0, prepend=0)
                raw += c.size * 2
                for k, (e, side) in variants(d).items():
                    sizes[k] = sizes.get(k, 0) + size(zz(e)) + side
        for k, n in sizes.items():
            out.append(dict(recording=rid, reference=k, ratio=round(raw / n, 4),
                            change=round(sizes["none"] / n - 1, 4)))
        print(f"{rid:22s} " + "  ".join(f"{k} {sizes['none'] / n - 1:+.1%}" for k, n in sizes.items() if k != "none"),
              flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
