"""Compute the data for the page's explanations of deltazz and muxpred, from one second of a Neuropixels 1.0 recording.

    python scripts/explainer_data.py      # results/explainer.json

deltazz: one channel's samples around a spike, their differences and zigzag codes, the high and low bytes of 48 of
them with and without the filter, the sizes of the byte streams of one block (2000 samples by all channels) after
zstd level 1, and the compressed sizes of that block with a byte shuffle only, with deltazz, and with deltazz's Haar
mode. muxpred: the residuals after its per-channel and multichannel stages, computed with the codec's own C
functions, for 8 neighboring channels, histograms over all channels, the correlation of residuals between neighboring rows, and
order-0 entropies and coded sizes.
"""
import json
from pathlib import Path

import blosc2_deltazz as bd
import numpy as np
from muxpred import common, np1, perchannel
from muxpred._lib import lib
from numcodecs import Zstd

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDING = "ibl-zad025-ap"
# A channel whose values lie around zero, so that the high byte of its raw values alternates between 0x00 and 0xFF,
# and whose largest spike in the second (about -70) is of a typical size.
DZ_CHANNEL = 68
WINDOW = 240           # samples shown for deltazz
STRIP = 48             # values whose bytes are shown
BLOCK = 2000           # deltazz block length, samples by all channels
MUX_CHANNELS = range(96, 104)
MUX_WINDOW = 150
HIST_LIMIT = 40        # histograms cover -40..40, with values beyond counted in the end bins


def entropy(v):
    _, c = np.unique(v, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def zigzag(d):
    return ((d << 1) ^ (d >> 15)).astype(np.uint16)


def deltazz_data(x):
    # The window around the channel's largest negative peak (a spike).
    ch = DZ_CHANNEL
    t = int(np.argmin(x[:, ch]))
    t0 = int(np.clip(t - WINDOW // 3, 1, x.shape[0] - WINDOW))
    raw = x[t0 - 1:t0 + WINDOW, ch].astype(np.int64)
    diff = np.diff(raw).astype(np.int16)
    zz = zigzag(diff)
    raw = raw[1:].astype(np.int16)
    s0 = WINDOW // 3 - STRIP // 2
    strip_raw = raw[s0:s0 + STRIP].view(np.uint16)
    strip_zz = zz[s0:s0 + STRIP]

    block = np.ascontiguousarray(x[:BLOCK])
    d = np.diff(block.astype(np.int64), axis=0, prepend=0).astype(np.int16)   # first row is kept as it is
    zb = zigzag(d)
    z = Zstd(level=1)
    streams = {}
    for name, v in (("shuffle", block.view(np.uint16)), ("deltazz", zb)):
        lo, hi = (v & 0xFF).astype(np.uint8), (v >> 8).astype(np.uint8)
        streams[name] = dict(high=len(z.encode(hi.tobytes())), low=len(z.encode(lo.tobytes())),
                             high_zero=float(np.mean(hi == 0)))
    frames = {"shuffle": len(bd.encode_chunk(block, (BLOCK, block.shape[1]), filters=(bd.Filter.SHUFFLE,))),
              "deltazz": len(bd.encode_chunk(block, (BLOCK, block.shape[1]), filters_meta=[bd.Deltazz.TIME, 0])),
              "haar": len(bd.encode_chunk(block, (BLOCK, block.shape[1]), filters_meta=[bd.Deltazz.TIME_HAAR, 0]))}
    return dict(channel=int(ch), start=t0, raw=raw.tolist(), diff=diff.tolist(), zigzag=zz.tolist(),
                strip_start=s0, strip_raw_high=(strip_raw >> 8).tolist(), strip_raw_low=(strip_raw & 0xFF).tolist(),
                strip_zz_high=(strip_zz >> 8).tolist(), strip_zz_low=(strip_zz & 0xFF).tolist(),
                block_shape=list(block.shape), block_bytes=block.nbytes, streams=streams, frames=frames)


def muxpred_stages(x):
    """Stage-1 and stage-2 residuals of np1.encode for chunk x, by the same calls."""
    T, C = x.shape
    coef = np1.fit_lpc(x, 16).astype(np.int32)
    r = np.empty((T, C), np.int32)
    m = np.empty((T, C), np.int32)
    lib.npx_s1_resid(x.ctypes.data, T, C, coef.ctypes.data, 16, common.Q, r.ctypes.data, m.ctypes.data)
    wm, tw, toff, tch, tlag = np1.fit_stage2(r, m, 2, 3)
    e = np.empty_like(r)
    wm32, tw32 = wm.astype(np.int32), tw.astype(np.int32)
    lib.npx_s2_resid(r.ctypes.data, m.ctypes.data, T, C, wm32.ctypes.data, toff.ctypes.data, tch.ctypes.data,
                     tlag.ctypes.data, tw32.ctypes.data, common.Q2, e.ctypes.data)
    return r, e


def hist(v, lo, hi, nbins):
    edges = np.linspace(lo, hi, nbins + 1)
    c, _ = np.histogram(np.clip(v, lo, hi - 1e-9), edges)
    return dict(edges=edges.tolist(), fraction=(c / c.sum()).round(5).tolist())


def muxpred_data(x):
    r, e = muxpred_stages(x)
    chans = list(MUX_CHANNELS)
    # The window in which the mean stage-1 residual of the shown channels varies most, where shared noise is visible.
    mean = r[:, chans].mean(axis=1)
    var = np.convolve(mean ** 2, np.ones(MUX_WINDOW), mode="valid")
    t0 = int(np.argmax(var))
    w = slice(t0, t0 + MUX_WINDOW)
    T, C = x.shape
    coded = {"perchannel": len(perchannel.encode(x)) * 8 / (T * C), "np1": len(np1.encode(x)) * 8 / (T * C)}
    # Correlation between the residuals of channels in neighboring rows (c and c + 2), median over the probe.
    rowcorr = {name: float(np.median([np.corrcoef(v[:, c], v[:, c + 2])[0, 1] for c in range(C - 2)]))
               for name, v in (("stage1", r.astype(float)), ("stage2", e.astype(float)))}
    xr = x.astype(np.int64)
    centered = xr - np.median(xr, axis=0)
    return dict(
        channels=chans, slot=common.SLOT[chans].tolist(), adc=common.ADC[chans].tolist(), start=t0,
        raw=xr[w][:, chans].T.tolist(), stage1=r[w][:, chans].T.tolist(), stage2=e[w][:, chans].T.tolist(),
        hist_raw=hist(centered.ravel(), -HIST_LIMIT, HIST_LIMIT, 80),
        hist_stage1=hist(r.ravel(), -HIST_LIMIT, HIST_LIMIT, 80), hist_stage2=hist(e.ravel(), -HIST_LIMIT, HIST_LIMIT, 80),
        entropy=dict(raw=float(np.mean([entropy(x[:, c]) for c in range(C)])),
                     stage1=float(np.mean([entropy(r[:, c]) for c in range(C)])),
                     stage2=float(np.mean([entropy(e[:, c]) for c in range(C)]))),
        coded=coded, rowcorr=rowcorr,
        probe=dict(channels=list(range(48)), slot=common.SLOT[:48].tolist(), adc=common.ADC[:48].tolist()))


def main():
    rec = {r.id: r for r in manifest.load()}[RECORDING]
    seg = np.load(rec.segment_paths()[len(rec.positions) // 2])
    x = np.ascontiguousarray(seg[:int(rec.rate)])
    out = dict(recording=RECORDING, dandiset=rec.dandiset, rate=rec.rate, deltazz=deltazz_data(x), muxpred=muxpred_data(x))
    path = ROOT / "results" / "explainer.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size // 1024} KiB)")
    m = out["muxpred"]
    print("deltazz channel", out["deltazz"]["channel"], "streams", out["deltazz"]["streams"], "frames", out["deltazz"]["frames"])
    print("muxpred entropy", m["entropy"], "coded", m["coded"], "slots", m["slot"])


if __name__ == "__main__":
    main()
