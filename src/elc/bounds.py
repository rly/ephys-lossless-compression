"""Order-0 entropy of each recording after simple predictors, as a reference for the codecs' ratios.

    python -m elc.bounds

For each recording, the first five one-second chunks of the middle segment are taken, and the order-0 (memoryless)
entropy of each channel's values is computed for three signals: the raw values, the differences between consecutive
samples, and the residuals of an order-16 linear predictor fitted to each channel and chunk. The entropy in bits per
sample, H, corresponds to a compression ratio of 16 / H for an ideal coder that codes every value independently with
the channel's own value distribution, with no side information. Codecs that exploit dependence between residuals or
between channels can do better, so these are reference points rather than limits.

Writes results/bounds.json.
"""
import json

import numpy as np

from . import manifest

CHUNKS = 5
ORDER = 16


def h0(v):
    """Order-0 entropy in bits per value of an integer array."""
    _, counts = np.unique(v, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def lpc_residual(x, order):
    """Residual of a least-squares linear predictor of the given order, rounded to integers."""
    s = x.astype(np.float64)
    X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
    a = np.linalg.lstsq(X, s[order:], rcond=None)[0]
    return np.round(s[order:] - X @ a).astype(np.int64)


def recording_bounds(rec):
    x = np.load(rec.segment_path(rec.positions[len(rec.positions) // 2]))
    rows = rec.chunk_samples
    h = {"raw": [], "diff": [], f"lpc{ORDER}": []}
    for i in range(min(CHUNKS, x.shape[0] // rows)):
        c = x[i * rows:(i + 1) * rows].astype(np.int64)
        for ch in range(c.shape[1]):
            v = c[:, ch]
            h["raw"].append(h0(v))
            h["diff"].append(h0(np.diff(v)))
            h[f"lpc{ORDER}"].append(h0(lpc_residual(v, ORDER)))
    bits = {k: float(np.mean(v)) for k, v in h.items()}
    return dict(recording=rec.id, group=rec.group, bits_per_sample=bits,
                ratio={k: 16 / b if b > 0 else None for k, b in bits.items()})


def main():
    out = []
    for rec in manifest.load():
        if not rec.segment_path(rec.positions[len(rec.positions) // 2]).exists():
            continue
        r = recording_bounds(rec)
        out.append(r)
        print(f"{rec.id:28s} " + "  ".join(f"{k} {v:.2f} bits ({r['ratio'][k]:.2f})"
                                            for k, v in r["bits_per_sample"].items()), flush=True)
    (manifest.REPO / "results" / "bounds.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
