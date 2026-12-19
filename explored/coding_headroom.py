"""Measure how close deltazig's coding comes to the order-0 entropy of its zigzagged time differences.

For the first chunks of a recording's middle segment, the values that deltazig codes without the Haar mode (each
channel's difference from its previous sample, zigzag-coded) are summarized as bits per sample in six ways:

- deltazig: the size of the chunk compressed by Blosc2 with deltazig, shuffle and zstd level 1, in the benchmark's
  blocks (blosc2_deltazig.time_blocks);
- entropy_block: the order-0 entropy of the values of each block, all channels together, which is the size an
  ideal coder with one table per block would reach;
- entropy_channel: the same for each channel of each block separately (one table per channel and block);
- rice_2000, rice_256, rice_64: Golomb-Rice codes with the best parameter for each channel in each partition of 2000,
  256 or 64 samples, plus 4 bits per parameter, which is a size a simple coder can reach.

It also records the share of zigzag values of at least 64 and at least 256. The first sample of each chunk is left
out of the entropies and Rice codes, because deltazig stores it as it is.

Usage: python explored/coding_headroom.py [--recordings ID ...] [--chunks 4] [--out explored/results/coding_headroom.csv]
"""
import argparse
import csv
from pathlib import Path

import blosc2_deltazig as bd
import numpy as np

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-zad025-ap", "jazayeri-perle-ap", "ibl-cshl047-lf", "buzsaki-cgm32-128", "allen-vbn-1044385384-ap",
              "frank-wilbur-512"]
PARTITIONS = [2000, 256, 64]
FIELDS = ["group", "recording", "chunks", "samples", "share_ge_64", "share_ge_256", "deltazig", "entropy_block",
          "entropy_channel"] + [f"rice_{p}" for p in PARTITIONS]


def entropy_bits(v):
    """Total order-0 entropy of the values in v, in bits."""
    _, c = np.unique(v, return_counts=True)
    p = c / c.sum()
    return float(-(c * np.log2(p)).sum())


def rice_bits(z, part):
    """Total size in bits of z (samples by channels) in Golomb-Rice codes with the best parameter k for each channel
    in each partition of part samples: (v >> k) + 1 + k bits for each value v, and 4 bits for each k."""
    total = 0
    for s in range(0, z.shape[0], part):
        b = z[s:s + part]
        costs = np.stack([(b >> k).sum(0) + b.shape[0] * (1 + k) for k in range(16)])
        total += int(costs.min(0).sum()) + 4 * b.shape[1]
    return total


def measure(rec, nchunks):
    x = np.load(rec.segment_paths()[len(rec.positions) // 2])
    rows = rec.chunk_samples
    acc = dict.fromkeys(FIELDS[2:], 0)
    for i in range(min(x.shape[0] // rows, nchunks)):
        c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
        blocks = bd.time_blocks(c.shape)
        d = np.diff(c.astype(np.int64), axis=0)
        z = (d << 1) ^ (d >> 63)
        B = blocks[0]
        acc["chunks"] += 1
        acc["samples"] += z.size
        acc["share_ge_64"] += int((z >= 64).sum())
        acc["share_ge_256"] += int((z >= 256).sum())
        acc["deltazig"] += 8 * len(bd.encode_chunk(c, blocks, filters_meta=[bd.Deltazig.TIME, 0])) * z.size / c.size
        acc["entropy_block"] += sum(entropy_bits(z[s:s + B]) for s in range(0, z.shape[0], B))
        acc["entropy_channel"] += sum(entropy_bits(z[s:s + B, j]) for s in range(0, z.shape[0], B)
                                      for j in range(z.shape[1]))
        for p in PARTITIONS:
            acc[f"rice_{p}"] += rice_bits(z, p)
    n = acc["samples"]
    return dict(group=rec.group, recording=rec.id, chunks=acc["chunks"], samples=n,
                **{k: acc[k] / n for k in FIELDS[4:]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--chunks", type=int, default=4, help="chunks per recording, from the start of the middle segment")
    ap.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "coding_headroom.csv")
    a = ap.parse_args()
    out = [measure(rec, a.chunks) for rec in manifest.select(a.recordings)]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: f"{v:.5f}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {a.out.relative_to(ROOT)}")
    print(f"{'recording':26s} {'>=64':>6s} {'>=256':>7s} | bits per sample: deltazig, entropy per block, per channel, "
          f"Rice per {', '.join(map(str, PARTITIONS))} samples")
    for r in out:
        print(f"{r['recording']:26s} {100 * r['share_ge_64']:5.1f}% {100 * r['share_ge_256']:6.2f}% | "
              + " ".join(f"{r[k]:5.2f}" for k in FIELDS[6:]))


if __name__ == "__main__":
    main()
