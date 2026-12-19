"""Order-0 empirical entropy (bits/sample) of residuals under several lossless integer predictors.

Entropy is computed per channel per 1 s chunk (each channel's own histogram), averaged over all values.
"""
import sys
from pathlib import Path

import numpy as np

CHUNK = 30_000
NC = 384

# Neuropixels 1.0 ADC sampling slot of each channel (ibl-neuropixel adc_shifts, version 1):
# 32 ADCs, each sampling 12 channels in turn; channels in the same slot are sampled at the same time.
adc = np.floor(np.arange(NC) / 24) * 2 + np.mod(np.arange(NC), 2)
slot = np.zeros(NC, dtype=int)
for a in np.unique(adc):
    slot[adc == a] = np.arange(12)


def h0_per_channel(e):
    """Mean order-0 entropy in bits/value, with a histogram per column."""
    total = 0.0
    for c in range(e.shape[1]):
        _, counts = np.unique(e[:, c], return_counts=True)
        p = counts / counts.sum()
        total += -(counts * np.log2(p)).sum()
    return total / e.size


def predictors(x):
    x = x.astype(np.int32)
    d1 = np.diff(x, axis=0, prepend=0)
    d2 = np.diff(d1, axis=0, prepend=0)
    out = {"raw": x, "time diff (order 1)": d1, "time diff (order 2)": d2}
    # common mode of the time diff across all channels at each sample
    cm = np.round(np.median(d1, axis=1, keepdims=True)).astype(np.int32)
    out["order 1 minus global median"] = d1 - cm
    # common mode per ADC slot (32 channels sampled at the same instant)
    cms = np.zeros_like(d1)
    for s in range(12):
        m = slot == s
        cms[:, m] = np.round(np.median(d1[:, m], axis=1, keepdims=True)).astype(np.int32)
    out["order 1 minus slot median"] = d1 - cms
    # per-channel LPC, order 4, least squares, coefficients rounded to 1/4096
    lpc = np.empty_like(x)
    for c in range(NC):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[3 - k:len(s) - 1 - k] for k in range(4)], axis=1)
        coef = np.round(np.linalg.lstsq(X, s[4:], rcond=None)[0] * 4096) / 4096
        pred = np.zeros_like(s)
        pred[4:] = X @ coef
        lpc[:, c] = x[:, c] - np.round(pred).astype(np.int32)
    out["LPC order 4 per channel"] = lpc
    lpcs = np.zeros_like(lpc)
    for s_ in range(12):
        m = slot == s_
        lpcs[:, m] = np.round(np.median(lpc[:, m], axis=1, keepdims=True)).astype(np.int32)
    out["LPC 4 minus slot median"] = lpc - lpcs
    return out


if __name__ == "__main__":
    SEGS = Path(sys.argv[1])
    segs = sorted(SEGS.glob("*.npy"))
    acc = {}
    for seg in segs:
        x = np.load(seg)
        for i in (0, 4, 9):  # three 1 s chunks per segment
            for name, e in predictors(x[i * CHUNK:(i + 1) * CHUNK]).items():
                acc.setdefault(name, []).append(h0_per_channel(e))
    for name, v in acc.items():
        b = np.mean(v)
        print(f"{name:32s} {b:5.2f} bits/sample  -> ratio bound {16 / b:4.2f}")
