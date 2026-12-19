"""Lossless Neuropixels 1.0 chunk codec with multichannel prediction.

Stage 1: per-channel integer LPC of order P (Q12 coefficients).
Stage 2: each channel's LPC residual is predicted from the causal previous-ADC-slot mean and from residuals of
         channels within `rows` rows at lags 0..`lags`, where lag 0 is allowed only for
         channels decoded earlier at the same sample (slot by slot, ascending index within a slot), plus the
         channel's own residual at lags 1..`lags`. Weights are fitted by least squares per chunk, Q8.
Entropy:  per-channel adaptive range coder whose table starts from a discretized Gaussian of the channel's robust
          width (one stored byte per channel).
Side information (LPC coefficients, stage-2 weights, widths, stream lengths) is stored with pcodec and counted.
"""
import ctypes
import struct
from pathlib import Path

import numpy as np
import pcodec

HERE = Path(__file__).resolve().parent
NC, Q, Q2, K = 384, 12, 8, 192
PRIOR_WEIGHT, INC = 30000, 8

adc = np.floor(np.arange(NC) / 24) * 2 + np.mod(np.arange(NC), 2)
slot = np.zeros(NC, dtype=int)
for a in np.unique(adc):
    slot[adc == a] = np.arange(12)
SLOT_CHANS = np.concatenate([np.flatnonzero(slot == s) for s in range(12)]).astype(np.int32)
SLOT_N = np.array([np.sum(slot == s) for s in range(12)], dtype=np.int32)
POS = np.empty(NC, dtype=int)
POS[SLOT_CHANS] = np.arange(NC)

P_ = ctypes.c_void_p
pred = ctypes.CDLL(str(HERE.parent / "c" / "libnpxpred.dylib"))
pred.npx_residuals.argtypes = [P_, ctypes.c_int64, ctypes.c_int32, P_, ctypes.c_int32, ctypes.c_int32, P_, P_,
                               ctypes.c_int32, P_, P_]
pred.npx_decode2.argtypes = [P_, ctypes.c_int64, ctypes.c_int32, P_, ctypes.c_int32, ctypes.c_int32, P_, P_, P_,
                             P_, P_, ctypes.c_int32, P_, P_, ctypes.c_int32, P_, P_]
rc = ctypes.CDLL(str(HERE.parent / "c" / "librc.dylib"))
rc.rc_encode.restype = ctypes.c_int64
rc.rc_encode.argtypes = [P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, ctypes.c_uint32, P_,
                         ctypes.c_int64, P_]
rc.rc_decode.argtypes = [P_, P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, ctypes.c_uint32, P_]
rc.rc2_encode.restype = ctypes.c_int64
rc.rc2_encode.argtypes = [P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, P_, P_, ctypes.c_uint32, P_,
                          ctypes.c_int64, P_]
rc.rc2_decode.argtypes = [P_, P_, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, P_, P_, P_, ctypes.c_uint32, P_]
THRESHOLDS = {1: [], 3: [40, 80], 5: [32, 48, 72, 104], 7: [24, 36, 48, 64, 88, 120]}  # activity/width, Q4


def taps(rows, lags):
    """Tap layout (neighbor channel, lag) for every channel, deterministic from (rows, lags)."""
    off, ch, lag = [0], [], []
    for c in range(NC):
        for o in range(-2 * rows, 2 * rows + 1):
            nb = c + o
            if nb < 0 or nb >= NC:
                continue
            for lg in range(0, lags + 1):
                if (o == 0 and lg == 0) or (lg == 0 and POS[nb] > POS[c]):
                    continue
                ch.append(nb)
                lag.append(lg)
        off.append(len(ch))
    return np.array(off, np.int32), np.array(ch, np.int32), np.array(lag, np.int32)


def fit_lpc(x, order):
    coef = np.zeros((x.shape[1], order), dtype=np.int64)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        coef[c] = np.clip(np.round(np.linalg.lstsq(X, s[order:], rcond=None)[0] * (1 << Q)), -32768, 32767)
    return coef


def gauss_init(sig_q, factors_q=None):
    """Initial counts per (channel, context) from the stored width byte (width = byte / 8), scaled per context by
    the stored factor (factor = byte / 32)."""
    sig = np.maximum(sig_q, 1) / 8
    if factors_q is not None:
        sig = (sig[:, None] * (np.maximum(factors_q, 1) / 32)[None, :]).ravel()
    u = np.arange(K - 1)
    val = np.where(u % 2 == 0, u // 2, -(u + 1) // 2)
    p = np.exp(-0.5 * (val[None, :] / sig[:, None]) ** 2)
    p = np.concatenate([p, np.full((len(sig), 1), 1e-4)], axis=1)
    p /= p.sum(1, keepdims=True)
    return np.maximum(1, np.round(p * PRIOR_WEIGHT)).astype(np.uint32)


def lagged(v, lag):
    if lag == 0:
        return v
    out = np.zeros_like(v)
    out[lag:] = v[:-lag]
    return out


def contexts(e_cm, sig_q, thr):
    """The context of every residual, as rc2 computes it."""
    a = np.abs(e_cm)
    act = np.zeros_like(a)
    act[:, 1:] += a[:, :-1]
    act[:, 2:] += a[:, :-2]
    act[1:] += a[:-1]
    act[2:] += a[:-2]
    k = np.zeros(a.shape, dtype=np.int64)
    for t_ in thr:
        k += (act * 128 >= t_ * sig_q[:, None])
    return k


def encode(x, order=16, rows=2, lags=3, nctx=1):
    T, C = x.shape
    coef = fit_lpc(x, order)
    r = np.empty((T, C), dtype=np.int64)
    m = np.empty((T, C), dtype=np.int64)
    pred.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, SLOT_CHANS.ctypes.data,
                       SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
    toff, tch, tlag = taps(rows, lags)
    wm = np.zeros(C, dtype=np.int64)
    tw = np.zeros(len(tch), dtype=np.int64)
    e = np.empty_like(r)
    for c in range(C):
        js = range(toff[c], toff[c + 1])
        F = np.stack([m[:, c]] + [lagged(r[:, tch[j]], tlag[j]) for j in js], axis=1)
        w = np.linalg.lstsq(F.astype(np.float64), r[:, c].astype(np.float64), rcond=None)[0]
        wi = np.clip(np.round(w * (1 << Q2)), -32768, 32767).astype(np.int64)
        wm[c] = wi[0]
        tw[toff[c]:toff[c + 1]] = wi[1:]
        e[:, c] = r[:, c] - ((F @ wi + (1 << (Q2 - 1))) >> Q2)
    e_cm = np.ascontiguousarray(e.T)
    sig_q = np.clip(np.round(1.4826 * np.median(np.abs(e_cm), axis=1) * 8), 1, 255).astype(np.int64)
    out = np.empty(e_cm.size * 4 + 4096, dtype=np.uint8)
    lens = np.empty(C, dtype=np.int64)
    if nctx == 1:
        factors_q = np.zeros(0, dtype=np.int64)
        init = gauss_init(sig_q)
        n = rc.rc_encode(e_cm.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size,
                         lens.ctypes.data)
    else:
        thr = np.array(THRESHOLDS[nctx], dtype=np.int32)
        k = contexts(e_cm, sig_q, thr)
        sig = sig_q / 8
        factors = []
        for j in range(nctx):
            ratios = [1.4826 * np.median(np.abs(e_cm[c][k[c] == j])) / sig[c]
                      for c in range(C) if np.sum(k[c] == j) >= 200]
            factors.append(np.median(ratios) if ratios else 1.0)
        factors_q = np.clip(np.round(np.array(factors) * 32), 1, 255).astype(np.int64)
        init = gauss_init(sig_q, factors_q)
        n = rc.rc2_encode(e_cm.ctypes.data, C, T, nctx, thr.ctypes.data, sig_q.ctypes.data, init.ctypes.data, INC,
                          out.ctypes.data, out.size, lens.ctypes.data)
    assert n > 0
    side = pcodec.standalone.simple_compress(
        np.concatenate([coef.ravel(), wm, tw, sig_q, lens, factors_q]).astype(np.int32), pcodec.ChunkConfig())
    return struct.pack("<IHBBBBI", T, C, order, rows, lags, nctx, len(side)) + side + out[:n].tobytes()


def decode(buf):
    T, C, order, rows, lags, nctx, nside = struct.unpack_from("<IHBBBBI", buf, 0)
    h = struct.calcsize("<IHBBBBI")
    side = pcodec.standalone.simple_decompress(buf[h:h + nside]).astype(np.int64)
    toff, tch, tlag = taps(rows, lags)
    i = 0
    coef = np.ascontiguousarray(side[i:i + C * order].reshape(C, order)); i += C * order
    wm = np.ascontiguousarray(side[i:i + C]); i += C
    tw = np.ascontiguousarray(side[i:i + len(tch)]); i += len(tch)
    sig_q = side[i:i + C]; i += C
    lens = np.ascontiguousarray(side[i:i + C]); i += C
    body = np.frombuffer(buf[h + nside:], dtype=np.uint8)
    e_cm = np.empty((C, T), dtype=np.int64)
    if nctx == 1:
        init = gauss_init(sig_q)
        rc.rc_decode(body.ctypes.data, lens.ctypes.data, C, T, 1, init.ctypes.data, INC, e_cm.ctypes.data)
    else:
        factors_q = side[i:i + nctx]
        sig_q = np.ascontiguousarray(sig_q)
        thr = np.array(THRESHOLDS[nctx], dtype=np.int32)
        init = gauss_init(sig_q, factors_q)
        rc.rc2_decode(body.ctypes.data, lens.ctypes.data, C, T, nctx, thr.ctypes.data, sig_q.ctypes.data,
                      init.ctypes.data, INC, e_cm.ctypes.data)
    e = np.ascontiguousarray(e_cm.T)
    x = np.empty((T, C), dtype=np.int16)
    r = np.empty((T, C), dtype=np.int64)
    pred.npx_decode2(e.ctypes.data, T, C, coef.ctypes.data, order, Q, wm.ctypes.data, toff.ctypes.data,
                     tch.ctypes.data, tlag.ctypes.data, tw.ctypes.data, Q2, SLOT_CHANS.ctypes.data,
                     SLOT_N.ctypes.data, 12, x.ctypes.data, r.ctypes.data)
    return x
