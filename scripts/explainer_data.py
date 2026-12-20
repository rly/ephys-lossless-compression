"""Compute the data for the page's explanations of deltazig and muxpred, from one second of a Neuropixels 1.0 recording.

    python scripts/explainer_data.py      # results/explainer.json

deltazig: one channel's samples around a spike, their differences and zigzag codes, the high and low bytes of 48 of
them with and without the transform, the histograms, order-0 entropies and sizes after zstd level 1 of the byte streams
of one tile (2000 samples by all channels), and the sizes of that tile with zstd level 1 on its byte planes alone, and
as a chunk of the deltazig format in each mode, encoded by the C library. muxpred: the residuals after its per-channel and multichannel stages, computed with the codec's own C
functions, for 8 neighboring channels, histograms over all channels, the correlation of residuals between neighboring rows, and
order-0 entropies and coded sizes. deltazig's Haar mode, from one second of the LF band of another Neuropixels 1.0
recording: the time differences of 16 neighboring channels at one sample and the row after each level of the integer
Haar transform, and the median magnitude and compressed sizes of one tile of all channels in both modes. The
transform shown is checked against the byte planes of the C library's chunk.
"""
import json
from pathlib import Path

import numpy as np
from muxpred import common, np1, perchannel
from muxpred._lib import lib
from numcodecs import Zstd

from elc import deltazig_c, manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDING = "ibl-zad025-ap"
# A channel whose values lie around zero, so that the high byte of its raw values alternates between 0x00 and 0xFF,
# and whose largest spike in the second (about -70) is of a typical size.
DZ_CHANNEL = 68
WINDOW = 240           # samples shown for deltazig
STRIP = 48             # values whose bytes are shown
BLOCK = 2000           # deltazig tile length, samples by all channels
HAAR_RECORDING = "ibl-cshl047-lf"
HAAR_CHANNELS = range(96, 112)   # 16 neighboring channels, so that the transform has 4 levels without unpaired values
MUX_CHANNELS = range(96, 104)
MUX_WINDOW = 150
HIST_LIMIT = 40        # histograms cover -40..40, with values beyond counted in the end bins


def entropy(v):
    _, c = np.unique(v, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def zigzag(d):
    return ((d << 1) ^ (d >> 15)).astype(np.uint16)


def deltazig_data(x):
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
    for name, v in (("shuffle", block.view(np.uint16)), ("deltazig", zb)):
        lo, hi = (v & 0xFF).astype(np.uint8), (v >> 8).astype(np.uint8)
        streams[name] = dict(high=len(z.encode(hi.tobytes())), low=len(z.encode(lo.tobytes())),
                             high_zero=float(np.mean(hi == 0)),
                             # How often each byte value occurs in each stream, and the order-0 entropy in bits per byte.
                             high_hist=np.bincount(hi.ravel(), minlength=256).tolist(),
                             low_hist=np.bincount(lo.ravel(), minlength=256).tolist(),
                             high_entropy=entropy(hi), low_entropy=entropy(lo))
    frames = {"shuffle": streams["shuffle"]["high"] + streams["shuffle"]["low"],
              "deltazig": len(deltazig_c.encode(block, mode=0, block_rows=BLOCK)),
              "haar": len(deltazig_c.encode(block, mode=1, block_rows=BLOCK))}
    return dict(channel=int(ch), start=t0, raw=raw.tolist(), diff=diff.tolist(), zigzag=zz.tolist(),
                strip_start=s0, strip_raw_high=(strip_raw >> 8).tolist(), strip_raw_low=(strip_raw & 0xFF).tolist(),
                strip_zz_high=(strip_zz >> 8).tolist(), strip_zz_low=(strip_zz & 0xFF).tolist(),
                block_shape=list(block.shape), block_bytes=block.nbytes, streams=streams, frames=frames)


def haar_levels(row):
    """The row after each level of deltazig's integer Haar transform, laid out as the format stores it: at a level of
    length n, the pairs (2j, 2j + 1) become a low value e + (h >> 1) at position j and a high value h = o - e at
    position n - n // 2 + j, and an unpaired last value moves to position n // 2. The next level transforms the low
    values. Returns the row before the first level and after every level."""
    buf, lo, out = [int(v) for v in row], [int(v) for v in row], []
    out.append(list(buf))
    n = len(buf)
    while n >= 2:
        m = n // 2
        hi = [lo[2 * j + 1] - lo[2 * j] for j in range(m)]
        low = [lo[2 * j] + (hi[j] >> 1) for j in range(m)] + ([lo[n - 1]] if n & 1 else [])
        buf[n - m:n] = hi
        buf[:len(low)] = low
        lo, n = low, m + (n & 1)
        out.append(list(buf))
    return out


def chunk_planes(chunk, shape):
    """The byte planes of a deltazig chunk of one tile and two-byte values, read from its directory (SPEC.md section 6)."""
    header = 24 + 8 * len(shape)
    zstd = Zstd()
    offset = header + 11
    planes = []
    for k in range(2):
        coding, length = chunk[header + 1 + 5 * k], int.from_bytes(chunk[header + 2 + 5 * k:header + 6 + 5 * k], "little")
        data = chunk[offset:offset + length]
        offset += length
        size = shape[0] * shape[1]
        plane = bytes(size) if coding == 1 else data if coding == 0 else zstd.decode(data)
        planes.append(np.frombuffer(plane, np.uint8).reshape(shape))
    return planes


def haar_data(x, rec):
    rows = deltazig_c.recommended_block_rows(x.shape, x.dtype)
    block = np.ascontiguousarray(x[:rows])
    d = np.diff(block.astype(np.int64), axis=0, prepend=0)       # first row is kept as it is
    # The sample of the block, after its first row, at which the 16 channels share the largest difference: the
    # largest magnitude of their mean less twice their standard deviation.
    w = d[1:, HAAR_CHANNELS.start:HAAR_CHANNELS.stop]
    t = int(np.argmax(np.abs(w.mean(1)) - 2 * w.std(1))) + 1
    h = np.array([haar_levels(r)[-1] for r in d])
    # The C library's output must match this transform: the byte planes of its chunk in the Haar mode are the low and
    # high bytes of the zigzag-coded transform.
    zz = ((h << 1) ^ (h >> 63)).astype(np.uint16)
    haar_chunk = deltazig_c.encode(block, mode=1, block_rows=rows)
    frames = {"time": len(deltazig_c.encode(block, mode=0, block_rows=rows)), "haar": len(haar_chunk)}
    low, high = chunk_planes(haar_chunk, block.shape)
    if not (np.array_equal(low, zz & 0xFF) and np.array_equal(high, zz >> 8)):
        raise AssertionError("the Haar transform differs from the C library's")
    return dict(recording=HAAR_RECORDING, dandiset=rec.dandiset, rate=rec.rate, channel0=HAAR_CHANNELS.start,
                sample=t, levels=haar_levels(d[t, HAAR_CHANNELS.start:HAAR_CHANNELS.stop]),
                block_shape=list(block.shape), frames=frames,
                median_abs={"time": float(np.median(np.abs(d[1:]))), "haar": float(np.median(np.abs(h[1:])))})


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
    hrec = {r.id: r for r in manifest.load()}[HAAR_RECORDING]
    hseg = np.load(hrec.segment_paths()[len(hrec.positions) // 2])
    haar = haar_data(np.ascontiguousarray(hseg[:int(hrec.rate)]), hrec)
    out = dict(recording=RECORDING, dandiset=rec.dandiset, rate=rec.rate, deltazig=deltazig_data(x), muxpred=muxpred_data(x),
               haar=haar)
    path = ROOT / "results" / "explainer.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size // 1024} KiB)")
    m = out["muxpred"]
    print("deltazig channel", out["deltazig"]["channel"], "streams", out["deltazig"]["streams"], "frames", out["deltazig"]["frames"])
    print("haar sample", haar["sample"], "levels", haar["levels"][0], "->", haar["levels"][-1], "frames", haar["frames"],
          "median |v|", haar["median_abs"])
    print("muxpred entropy", m["entropy"], "coded", m["coded"], "slots", m["slot"])


if __name__ == "__main__":
    main()
