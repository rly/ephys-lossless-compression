"""(a) Test whether the AP data are corrected for the Neuropixels 1.0 ADC sampling stagger.
(b) Residual entropy of acquisition-aware predictors."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from entropy import h0_per_channel, slot  # noqa: E402

SEGS = Path(sys.argv[1])
NC = 384
CHUNK = 30_000


def group_delays(x, nfft=1024):
    """Delay (in samples) of each slot group's mean signal relative to slot 0, from the cross-spectrum phase."""
    g = np.stack([x[:, slot == k].astype(np.float64).mean(axis=1) for k in range(12)], axis=1)
    g -= g.mean(axis=0)
    n = (len(g) // nfft) * nfft
    w = np.hanning(nfft)[:, None]
    F = np.fft.rfft(g[:n].reshape(-1, nfft, 12) * w, axis=1)
    f = np.fft.rfftfreq(nfft)  # cycles/sample
    S00 = (np.abs(F[..., 0]) ** 2).mean(0)
    out = []
    for k in range(12):
        Skk = (np.abs(F[..., k]) ** 2).mean(0)
        S0k = (F[..., k] * np.conj(F[..., 0])).mean(0)
        coh = np.abs(S0k) ** 2 / (S00 * Skk)
        m = (coh > 0.5) & (f > 0) & (f < 0.3)
        # phase = -2 pi f tau for a delay tau of group k behind group 0; weighted least squares through origin
        ph = np.unwrap(np.angle(S0k))
        tau = -np.sum(coh[m] * ph[m] * f[m]) / np.sum(coh[m] * 2 * np.pi * f[m] ** 2) if m.sum() > 5 else np.nan
        out.append((tau, m.sum()))
    return out


def lpc_residual(x, order):
    out = np.empty(x.shape, dtype=np.int32)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        coef = np.round(np.linalg.lstsq(X, s[order:], rcond=None)[0] * 4096) / 4096
        pred = np.zeros_like(s)
        pred[order:] = X @ coef
        out[:, c] = x[:, c] - np.round(pred).astype(np.int32)
    return out


print("(a) common-mode delay of slot group k behind slot group 0, in samples (uncorrected: k/13)")
print("     " + " ".join(f"{k:5d}" for k in range(12)))
print("k/13 " + " ".join(f"{k / 13:5.2f}" for k in range(12)))
segs = sorted(SEGS.glob("*.npy"))
for seg in segs[::3]:
    d = group_delays(np.load(seg))
    print(f"{seg.stem[:4]}{seg.stem[-7:-3]} " + " ".join(f"{t:5.2f}" for t, _ in d), f"(bins used {min(n for _, n in d)}+)")

print("\n(b) residual entropy, bits/sample (3 chunks from each of 4 segments)")
acc = {}
for seg in segs[::3]:
    x = np.load(seg)
    for i in (0, 5, 9):
        c = x[i * CHUNK:(i + 1) * CHUNK].astype(np.int32)
        d1 = np.diff(c, axis=0, prepend=0)
        cms = np.zeros_like(d1)
        for s in range(12):
            m = slot == s
            cms[:, m] = np.round(np.median(d1[:, m], axis=1, keepdims=True)).astype(np.int32)
        r = d1 - cms
        # pair partner: even and odd channels c, c+1 share a slot (sampled at the same instant);
        # predict the odd channel's residual from the even channel's residual (causal within the sample)
        pair = r.copy()
        a = np.sum(r[:, 1::2] * r[:, ::2], axis=0) / np.sum(r[:, ::2] ** 2, axis=0)
        pair[:, 1::2] = r[:, 1::2] - np.round(r[:, ::2] * np.round(a * 64) / 64).astype(np.int32)
        cases = {
            "time diff": d1,
            "time diff - slot median": r,
            "  + simultaneous pair partner": pair,
            "LPC 4": lpc_residual(c, 4),
            "LPC 16": lpc_residual(c, 16),
            "LPC 32": lpc_residual(c, 32),
        }
        l16 = cases["LPC 16"]
        cm16 = np.zeros_like(l16)
        for s in range(12):
            m = slot == s
            cm16[:, m] = np.round(np.median(l16[:, m], axis=1, keepdims=True)).astype(np.int32)
        cases["LPC 16 - slot median"] = l16 - cm16
        for k, e in cases.items():
            acc.setdefault(k, []).append(h0_per_channel(e))
for k, v in acc.items():
    print(f"{k:32s} {np.mean(v):.3f}  ratio bound {16 / np.mean(v):.2f}")
