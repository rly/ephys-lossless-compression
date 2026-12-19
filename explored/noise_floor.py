"""How much of each channel's residual after linear prediction is the noise of the electronics.

On Neuropixels 1.0 probes, channel 191 is the reference site, which records the noise of the amplifier and converter
but no signal from the brain. For the middle segment of each recording, the first two seconds of channel 191 and of
every 24th channel are predicted from their own previous 16 samples (least squares on those two seconds), and the
order-0 entropy of the rounded residual is reported, with its standard deviation and the gain that a perfect linear
predictor of the residual from its own past would still give (half the log2 of the ratio of the arithmetic to the
geometric mean of its power spectrum, in bits per sample).

Usage: python explored/noise_floor.py [recording ID ...] [--out explored/results/noise_floor.csv]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ["ibl-zad025-ap", "jazayeri-perle-ap", "lemerre-147463-ap"]


def entropy(r):
    _, c = np.unique(r, return_counts=True)
    p = c / c.sum()
    return -(p * np.log2(p)).sum()


def lpc_residual(x, order=16):
    X = np.stack([x[order - k - 1:len(x) - k - 1] for k in range(order)], 1).astype(float)
    y = x[order:].astype(float)
    a, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - np.round(X @ a)


def flatness_gain(r, n=1000):
    p = (np.abs(np.fft.rfft(r[:len(r) // n * n].reshape(-1, n), axis=1)) ** 2).mean(0)[1:]
    return 0.5 * np.log2(p.mean() / np.exp(np.log(p).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="*", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "noise_floor.csv")
    a = ap.parse_args()
    recs = {r.id: r for r in manifest.load()}
    out = []
    for rid in a.recordings:
        r = recs[rid]
        x = np.load(r.segment_path(0.5), mmap_mode="r")[:2 * int(r.rate)].astype(np.int64)
        for c in [191] + [c for c in range(0, x.shape[1], 24) if c != 191]:
            e = lpc_residual(x[:, c])
            out.append(dict(recording=rid, channel=c, reference=c == 191, diff_bits=round(entropy(np.diff(x[:, c])), 3),
                            lpc16_bits=round(entropy(e), 3), lpc16_sd=round(e.std(), 2),
                            flatness_gain_bits=round(flatness_gain(e), 3)))
        ref = [o for o in out if o["recording"] == rid and o["reference"]][0]
        rest = [o["lpc16_bits"] for o in out if o["recording"] == rid and not o["reference"]]
        print(f"{rid}: channel 191 {ref['lpc16_bits']:.2f} bits after LPC16, other channels median {np.median(rest):.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
