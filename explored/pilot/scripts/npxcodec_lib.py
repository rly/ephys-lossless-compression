"""Residual computation shared by the experiments: per-channel integer LPC and causal common-mode removal."""
import ctypes
from pathlib import Path

import numpy as np
import pcodec

NC, Q, GQ = 384, 12, 6
LIB = Path(__file__).resolve().parent.parent / "c" / "libnpxpred.dylib"

adc = np.floor(np.arange(NC) / 24) * 2 + np.mod(np.arange(NC), 2)
slot = np.zeros(NC, dtype=int)
for a in np.unique(adc):
    slot[adc == a] = np.arange(12)
SLOT_CHANS = np.concatenate([np.flatnonzero(slot == s) for s in range(12)]).astype(np.int32)
SLOT_N = np.array([np.sum(slot == s) for s in range(12)], dtype=np.int32)

lib = ctypes.CDLL(str(LIB))
P_ = ctypes.c_void_p
lib.npx_residuals.argtypes = [P_, ctypes.c_int64, ctypes.c_int32, P_, ctypes.c_int32, ctypes.c_int32, P_, P_,
                              ctypes.c_int32, P_, P_]


def fit_lpc(x, order):
    coef = np.zeros((x.shape[1], order), dtype=np.int64)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        a = np.linalg.lstsq(X, s[order:], rcond=None)[0]
        coef[c] = np.clip(np.round(a * (1 << Q)), -32768, 32767)
    return coef


def residual_e(x, order, use_cm):
    T, C = x.shape
    coef = fit_lpc(x, order)
    r = np.empty((T, C), dtype=np.int64)
    m = np.empty((T, C), dtype=np.int64)
    lib.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, SLOT_CHANS.ctypes.data,
                      SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
    if not use_cm:
        return r
    mf = m.astype(np.float64)
    g = (r * mf).sum(0) / np.maximum((mf * mf).sum(0), 1.0)
    gain = np.clip(np.round(g * (1 << GQ)), -128, 127).astype(np.int64)
    return r - ((gain[None, :] * m + (1 << (GQ - 1))) >> GQ)


def side_bytes(x, order):
    """Bytes for the LPC coefficients and gains, coded as in npxcodec.encode."""
    coef = fit_lpc(x, order)
    return len(pcodec.standalone.simple_compress(
        np.concatenate([coef.ravel(), np.zeros(x.shape[1], np.int64)]).astype(np.int32), pcodec.ChunkConfig()))
