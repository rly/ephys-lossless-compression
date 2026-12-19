"""Residual entropy of predictors that need no side information except per-channel LPC coefficients:
the common mode is estimated only from channels a decoder has already reconstructed."""
import sys
from pathlib import Path

import numpy as np

SEGS = Path(sys.argv[1])
CHUNK, NC = 30_000, 384

# Neuropixels 1.0 ADC slot of each channel (ibl-neuropixel adc_shifts, version 1)
adc = np.floor(np.arange(NC) / 24) * 2 + np.mod(np.arange(NC), 2)
slot = np.zeros(NC, dtype=int)
for a in np.unique(adc):
    slot[adc == a] = np.arange(12)
SLOTS = [np.flatnonzero(slot == s) for s in range(12)]


def h0(e):
    t = 0.0
    for c in range(e.shape[1]):
        _, n = np.unique(e[:, c], return_counts=True)
        t -= (n * np.log2(n / n.sum())).sum()
    return t / e.size


def lpc_residual(x, order, q=12):
    """Integer LPC residual with Q`q` coefficients, as a decoder would reproduce it exactly."""
    out = np.empty(x.shape, dtype=np.int64)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        coef = np.round(np.linalg.lstsq(X, s[order:], rcond=None)[0] * (1 << q)).astype(np.int64)
        xi = x[:, c].astype(np.int64)
        pred = np.zeros(len(s), dtype=np.int64)
        Xi = np.stack([xi[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        pred[order:] = (Xi @ coef + (1 << (q - 1))) >> q
        out[:, c] = xi - pred
    return out


def cm_prev_slot(r, agg=np.median):
    """For slot s at sample t, the aggregate of slot s-1's residuals at t; for slot 0, slot 11's at t-1."""
    est = np.zeros_like(r)
    for s in range(12):
        if s == 0:
            prev = np.zeros(len(r), dtype=r.dtype)
            prev[1:] = np.round(agg(r[:-1][:, SLOTS[11]], axis=1)).astype(r.dtype)
        else:
            prev = np.round(agg(r[:, SLOTS[s - 1]], axis=1)).astype(r.dtype)
        est[:, SLOTS[s]] = prev[:, None]
    return est


def cm_all_prev(r):
    """For slot s at sample t, the median over all slots 0..s-1 at t (slot 0 falls back to slot 11 at t-1)."""
    est = np.zeros_like(r)
    for s in range(12):
        if s == 0:
            prev = np.zeros(len(r), dtype=r.dtype)
            prev[1:] = np.round(np.median(r[:-1][:, SLOTS[11]], axis=1)).astype(r.dtype)
        else:
            idx = np.concatenate(SLOTS[:s])
            prev = np.round(np.median(r[:, idx], axis=1)).astype(r.dtype)
        est[:, SLOTS[s]] = prev[:, None]
    return est


def scaled(r, est, q=6):
    """Per-channel least-squares gain on the estimate, quantized to 1/2^q (one small coefficient per channel)."""
    out = np.empty_like(r)
    for c in range(r.shape[1]):
        e = est[:, c].astype(np.float64)
        g = np.dot(r[:, c], e) / max(np.dot(e, e), 1.0)
        gi = int(round(g * (1 << q)))
        out[:, c] = r[:, c] - ((est[:, c] * gi + (1 << (q - 1))) >> q)
    return out


acc = {}
for seg in sorted(SEGS.glob("*.npy"))[::3]:
    x = np.load(seg)
    for i in (0, 5, 9):
        c = x[i * CHUNK:(i + 1) * CHUNK].astype(np.int64)
        d1 = np.diff(c, axis=0, prepend=0)
        r = lpc_residual(c, 16)
        cases = {
            "time diff": d1,
            "LPC16": r,
            "LPC16 - median(prev slot)": r - cm_prev_slot(r),
            "LPC16 - mean(prev slot)": r - cm_prev_slot(r, np.mean),
            "LPC16 - median(all prev slots)": r - cm_all_prev(r),
            "LPC16 - gain*median(prev slot)": scaled(r, cm_prev_slot(r)),
            "LPC16 - gain*median(all prev slots)": scaled(r, cm_all_prev(r)),
        }
        for k, e in cases.items():
            acc.setdefault(k, []).append(h0(e))
    print(seg.stem, flush=True)
for k, v in acc.items():
    print(f"{k:40s} {np.mean(v):.3f} bits  bound {16 / np.mean(v):.3f}")
