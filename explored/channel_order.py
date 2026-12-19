"""Measure whether reordering channels changes the gain of deltazig's Haar mode or of narrower blocks.

Two measurements, each with a channel order fitted on the first chunk of a recording's first segment and evaluated on
all chunks of its middle segment:

- haar: the change in compression ratio from the Haar mode (against the time difference alone, in the benchmark's
  blocks of all channels) with the channels in index order, in a learned order and in a random order. The learned order
  is the leaf order of an average-linkage clustering of the channels by the correlation of their time differences,
  with optimal leaf ordering, so that the pairs and pairs of pairs that the Haar transform combines are channels whose
  differences are most alike. Channels whose differences are constant go last.
- groups: the compression ratio of deltazig (time difference alone) in blocks of all channels, and in blocks of 64 and
  16 channels by the whole chunk with the channels in index order and sorted by the spread (interquartile range) of
  their time differences, so that each block, and the zstd tables built for it, holds channels with similar noise.

Usage: python explored/channel_order.py [haar|groups] [--recordings ID ...] [--out explored/results/channel_<kind>.csv]
"""
import argparse
import csv
from pathlib import Path

import blosc2_deltazig as bd
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = {
    "haar": ["buzsaki-cgm32-128", "buzsaki-e1513f1-128", "buzsaki-fcamk3-32", "buzsaki-ms21-128", "buzsaki-ymv07-64",
             "buzsaki-yutamouse33-96", "froemke-v118-16", "xiao-ephys77-32", "buzsaki-ms21-lfp", "ibl-zad025-ap",
             "ibl-cshl047-lf", "frank-wilbur-512"],
    "groups": ["ibl-zad025-ap", "jazayeri-perle-ap", "ibl-cshl047-lf", "frank-wilbur-512", "buzsaki-cgm32-128",
               "aind-682745-np1-ap"],
}
FIELDS = {
    "haar": ["group", "recording", "channels", "raw_bytes", "time_bytes", "haar_index_bytes", "haar_learned_bytes",
             "haar_random_bytes"],
    "groups": ["group", "recording", "channels", "raw_bytes", "all_bytes", "g64_index_bytes", "g64_sorted_bytes",
               "g16_index_bytes", "g16_sorted_bytes"],
}


def compressed(x, rows, mode, blocks=None):
    total = 0
    for i in range(x.shape[0] // rows):
        c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
        frame = bd.encode_chunk(c, blocks or bd.time_blocks(c.shape), filters_meta=[mode, 0])
        if not np.array_equal(bd.decode_chunk(frame, c.shape, c.dtype), c):
            raise AssertionError("a chunk decodes differently")
        total += len(frame)
    return total


def learned_order(d):
    live = np.flatnonzero(d.std(0) > 0)
    dist = pdist(d[:, live].T, metric="correlation")
    z = optimal_leaf_ordering(linkage(dist, method="average"), dist)
    return np.concatenate([live[leaves_list(z)], np.flatnonzero(d.std(0) == 0)])


def measure(kind, rec, rng):
    rows = rec.chunk_samples
    fit = np.diff(np.load(rec.segment_paths()[0])[:rows].astype(np.int64), axis=0)
    x = np.load(rec.segment_paths()[len(rec.positions) // 2])
    raw = (x.shape[0] // rows) * rows * x.shape[1] * x.dtype.itemsize
    row = dict(group=rec.group, recording=rec.id, channels=x.shape[1], raw_bytes=raw)
    if kind == "haar":
        H = bd.Deltazig.TIME_HAAR
        row.update(time_bytes=compressed(x, rows, bd.Deltazig.TIME), haar_index_bytes=compressed(x, rows, H),
                   haar_learned_bytes=compressed(np.ascontiguousarray(x[:, learned_order(fit)]), rows, H),
                   haar_random_bytes=compressed(np.ascontiguousarray(x[:, rng.permutation(x.shape[1])]), rows, H))
    else:
        q75, q25 = np.percentile(fit, [75, 25], axis=0)
        xs = np.ascontiguousarray(x[:, np.argsort(q75 - q25, kind="stable")])
        T = bd.Deltazig.TIME
        row.update(all_bytes=compressed(x, rows, T),
                   g64_index_bytes=compressed(x, rows, T, (rows, 64)), g64_sorted_bytes=compressed(xs, rows, T, (rows, 64)),
                   g16_index_bytes=compressed(x, rows, T, (rows, 16)), g16_sorted_bytes=compressed(xs, rows, T, (rows, 16)))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=["haar", "groups"])
    ap.add_argument("--recordings", nargs="*")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out_path = a.out or ROOT / "explored" / "results" / f"channel_{a.kind}.csv"
    rng = np.random.default_rng(0)
    out = [measure(a.kind, rec, rng) for rec in manifest.select(a.recordings or RECORDINGS[a.kind])]
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS[a.kind])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {out_path.relative_to(ROOT)}")
    for r in out:
        if a.kind == "haar":
            g = [100 * (r["time_bytes"] / r[k] - 1) for k in FIELDS["haar"][5:]]
            print(f"{r['recording']:26s} Haar gain: index {g[0]:+5.1f}%  learned {g[1]:+5.1f}%  random {g[2]:+5.1f}%")
        else:
            print(f"{r['recording']:26s} ratio: " + "  ".join(f"{k[:-6]} {r['raw_bytes'] / r[k]:.3f}"
                                                            for k in FIELDS["groups"][4:]))


if __name__ == "__main__":
    main()
