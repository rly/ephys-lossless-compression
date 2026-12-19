"""Fast implementation of the npxcodec2 format.

All prediction arithmetic is modulo 2^32 (see c/npxfast.c); for 10-bit data it equals the int64 arithmetic of
npxcodec2, so the two decode each other's output. The least-squares fits are solved from normal equations whose statistics are computed in C (stage 1 exactly,
stage 2 from full-chunk cross-correlations, which differ from the zero-padded design matrix only in the first and
last few samples). The decoder works on the block-transposed layout described in c/npxfast.c and decodes the
channel streams four at a time, optionally on several threads.
"""
import ctypes
import functools
import struct
from pathlib import Path

import numpy as np
import pcodec

import npxcodec2 as v2

HERE = Path(__file__).resolve().parent
NC, Q, Q2, K, INC = v2.NC, v2.Q, v2.Q2, v2.K, v2.INC
NK, NB = 24, 16
P_ = ctypes.c_void_p
I32, I64 = ctypes.c_int32, ctypes.c_int64
fast = ctypes.CDLL(str(HERE.parent / "c" / "libnpxfast.dylib"))
fast.npx_lpc_stats.argtypes = [P_, I64, I32, I32, P_, P_]
fast.npx_s2_stats.argtypes = [P_, I32, I32, P_, I64, I32, I32, I32, P_, P_, P_]
fast.npx_s1_resid.argtypes = [P_, I64, I32, P_, I32, I32, P_, P_]
fast.npx_s2_resid.argtypes = [P_, P_, I64, I32, P_, P_, P_, P_, P_, I32, P_]
fast.npx_decode3.argtypes = [P_, I64, P_, I32, I32, P_, P_, P_, P_, P_, P_, I32, I32, P_]
rc = ctypes.CDLL(str(HERE.parent / "c" / "librc.dylib"))
rc.rc_encode.restype = I64
rc.rc_encode.argtypes = [P_, I32, I64, ctypes.c_int, P_, ctypes.c_uint32, P_, I64, P_]
rc.rc_decode_fast.argtypes = [P_, P_, I32, I64, P_, ctypes.c_uint32, P_, I32]
HDR = "<IHBBBBI"


def fit_lpc(x, P):
    T, C = x.shape
    D = np.empty((C, P), np.int64)
    B = np.empty((C, P), np.int64)
    fast.npx_lpc_stats(x.ctypes.data, T, C, P, D.ctypes.data, B.ctypes.data)
    xf = x.astype(np.float64)
    G = np.empty((C, P, P))
    G[:, 0, :] = D
    for i in range(P - 1):
        j = np.arange(i, P - 1)
        G[:, i + 1, j + 1] = G[:, i, j] + xf[P - 2 - i][:, None] * xf[P - 2 - j].T - xf[T - 2 - i][:, None] * xf[T - 2 - j].T
    iu = np.triu_indices(P, 1)
    G[:, iu[1], iu[0]] = G[:, iu[0], iu[1]]
    G[:, np.arange(P), np.arange(P)] += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None] + 1e-9
    a = np.linalg.solve(G, B.astype(np.float64)[:, :, None])[:, :, 0]
    return np.clip(np.round(a * (1 << Q)), -32768, 32767).astype(np.int64)


@functools.lru_cache(maxsize=None)
def feature_index(rows, lags):
    """Per channel, the features (slot mean, then the taps of v2.taps) padded to a common count: the neighbor
    offset and lag of each tap, and a validity mask."""
    toff, tch, tlag = v2.taps(rows, lags)
    nf = int(np.max(np.diff(toff)))
    off = np.zeros((NC, nf), np.int64)
    lag = np.zeros((NC, nf), np.int64)
    ok = np.zeros((NC, nf), bool)
    for c in range(NC):
        n = toff[c + 1] - toff[c]
        off[c, :n] = tch[toff[c]:toff[c + 1]] - c
        lag[c, :n] = tlag[toff[c]:toff[c + 1]]
        ok[c, :n] = True
    return toff, tch, tlag, off, lag, ok


def fit_stage2(r, m, rows, lags):
    T, C = r.shape
    R, L = 2 * rows, lags
    toff, tch, tlag, off, lag, ok = feature_index(rows, lags)
    h, w = L, 2 * R
    rp = np.zeros((T + 2 * h, C + 2 * w))
    rp[h:h + T, w:w + C] = r
    mp = m.astype(np.float64)
    XC = np.empty((C, 2 * R + 1, 2 * L + 1))
    MC = np.empty((C, 2 * R + 1, L + 1))
    MM = np.empty(C)
    fast.npx_s2_stats(rp.ctypes.data, h, w, mp.ctypes.data, T, C, R, L, XC.ctypes.data, MC.ctypes.data,
                      MM.ctypes.data)
    c = np.arange(C)[:, None, None]
    a = c + off[:, :, None]                       # channel of feature f
    b = c + off[:, None, :]                       # channel of feature g
    d = lag[:, :, None] - lag[:, None, :]         # sum_u r_a(u) r_b(u + d)
    lo = np.minimum(a, b)
    swap = b < a
    dd = np.where(swap, -d, d)
    okp = ok[:, :, None] & ok[:, None, :]
    lo_c = np.clip(lo, 0, C - 1)
    Gt = np.where(okp, XC[lo_c, np.abs(b - a), dd + L], 0.0)
    nf = off.shape[1] + 1
    G = np.zeros((C, nf, nf))
    G[:, 1:, 1:] = Gt
    gm = np.where(ok, MC[np.arange(C)[:, None], off + R, lag], 0.0)
    G[:, 0, 1:] = gm
    G[:, 1:, 0] = gm
    G[:, 0, 0] = MM
    rhs = np.zeros((C, nf))
    rhs[:, 0] = MC[:, R, 0]
    row = np.clip(np.where(off >= 0, np.arange(C)[:, None], np.arange(C)[:, None] + off), 0, C - 1)
    rhs[:, 1:] = np.where(ok, XC[row, np.abs(off), np.where(off >= 0, -lag, lag) + L], 0.0)
    pad = np.concatenate([np.zeros((C, 1), bool), ~ok], axis=1)
    G[pad] = 0
    G[:, np.arange(nf), np.arange(nf)] += np.where(pad, 1.0, 0.0)
    G[:, np.arange(nf), np.arange(nf)] += 1e-9 * np.trace(G, axis1=1, axis2=2)[:, None] + 1e-9
    wts = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
    wi = np.clip(np.round(wts * (1 << Q2)), -32768, 32767).astype(np.int64)
    wm = wi[:, 0].copy()
    tw = wi[:, 1:][ok]
    return wm, tw, toff, tch, tlag


def encode(x, order=16, rows=2, lags=3):
    T, C = x.shape
    assert C == NC
    coef = fit_lpc(x, order)
    r = np.empty((T, C), np.int32)
    m = np.empty((T, C), np.int32)
    coef32 = coef.astype(np.int32)
    fast.npx_s1_resid(x.ctypes.data, T, C, coef32.ctypes.data, order, Q, r.ctypes.data, m.ctypes.data)
    wm, tw, toff, tch, tlag = fit_stage2(r, m, rows, lags)
    e = np.empty_like(r)
    wm32, tw32 = wm.astype(np.int32), tw.astype(np.int32)
    fast.npx_s2_resid(r.ctypes.data, m.ctypes.data, T, C, wm32.ctypes.data, toff.ctypes.data, tch.ctypes.data,
                      tlag.ctypes.data, tw32.ctypes.data, Q2, e.ctypes.data)
    e_cm = np.ascontiguousarray(e.T, dtype=np.int64)
    sig_q = np.clip(np.round(1.4826 * np.median(np.abs(e_cm), axis=1) * 8), 1, 255).astype(np.int64)
    init = v2.gauss_init(sig_q)
    out = np.empty(e_cm.size * 5 + 4096, np.uint8)
    lens = np.empty(C, np.int64)
    n = rc.rc_encode(e_cm.ctypes.data, C, T, 1, init.ctypes.data, INC, out.ctypes.data, out.size, lens.ctypes.data)
    assert n > 0
    side = pcodec.standalone.simple_compress(
        np.concatenate([coef.ravel(), wm, tw, sig_q, lens]).astype(np.int32), pcodec.ChunkConfig())
    return struct.pack(HDR, T, C, order, rows, lags, 1, len(side)) + side + out[:n].tobytes()


@functools.lru_cache(maxsize=None)
def block_taps(rows, lags):
    """Taps per block position k for the block-transposed decoder, and for every stored tap (in v2.taps order)
    the flat index of its weight in the (24, J, 16) weight array."""
    toff, tch, tlag = v2.taps(rows, lags)
    lists = []
    for k in range(NK):
        c = NK + k                                  # a channel of block 1, where every offset lies on the probe
        lst = []
        for o in range(-2 * rows, 2 * rows + 1):
            for lg in range(lags + 1):
                if (o == 0 and lg == 0) or (lg == 0 and v2.POS[c + o] > v2.POS[c]):
                    continue
                lst.append((o, lg))
        lists.append(lst)
    J = max(len(lst) for lst in lists)
    ntap = np.array([len(lst) for lst in lists], np.int32)
    tk = np.zeros((NK, J), np.int32)
    tdb = np.zeros((NK, J), np.int32)
    tl = np.zeros((NK, J), np.int32)
    pos = {}
    for k, lst in enumerate(lists):
        for j, (o, lg) in enumerate(lst):
            tk[k, j], tdb[k, j], tl[k, j] = (k + o) % NK, (k + o) // NK, lg
            pos[(k, o, lg)] = j
    dest = np.empty(len(tch), np.int64)
    for c in range(NC):
        b, k = divmod(c, NK)
        for i in range(toff[c], toff[c + 1]):
            j = pos[(k, int(tch[i]) - c, int(tlag[i]))]
            dest[i] = (k * J + j) * NB + b
    return ntap, tk, tdb, tl, J, dest, toff, tch


def to_block(a):
    """(..., 384) in channel order -> (..., 24, 16) block-transposed."""
    return np.ascontiguousarray(np.swapaxes(a.reshape(a.shape[:-1] + (NB, NK)), -1, -2))


def decode(buf, nthreads=1):
    T, C, order, rows, lags, nctx, nside = struct.unpack_from(HDR, buf, 0)
    assert C == NC and nctx == 1
    h = struct.calcsize(HDR)
    side = pcodec.standalone.simple_decompress(buf[h:h + nside]).astype(np.int64)
    ntap, tk, tdb, tl, J, dest, toff, tch = block_taps(rows, lags)
    i = 0
    coef = side[i:i + C * order].reshape(C, order); i += C * order
    wm = side[i:i + C]; i += C
    tw = side[i:i + len(tch)]; i += len(tch)
    sig_q = side[i:i + C]; i += C
    lens = np.ascontiguousarray(side[i:i + C])
    init = v2.gauss_init(sig_q)
    body = np.frombuffer(buf, np.uint8, offset=h + nside)
    e_cm = np.empty((C, T), np.int32)
    rc.rc_decode_fast(body.ctypes.data, lens.ctypes.data, C, T, init.ctypes.data, INC, e_cm.ctypes.data, nthreads)
    eb = np.ascontiguousarray(e_cm.reshape(NB, NK, T).transpose(2, 1, 0))
    coefb = np.ascontiguousarray(coef.reshape(NB, NK, order).transpose(1, 2, 0)).astype(np.int32)
    wmb = to_block(wm).astype(np.int32)
    twb = np.zeros(NK * J * NB, np.int32)
    twb[dest] = tw
    xb = np.empty((T, NK, NB), np.int16)
    fast.npx_decode3(eb.ctypes.data, T, coefb.ctypes.data, order, Q, wmb.ctypes.data, ntap.ctypes.data,
                     tk.ctypes.data, tdb.ctypes.data, tl.ctypes.data, twb.ctypes.data, J, Q2, xb.ctypes.data)
    return np.ascontiguousarray(xb.transpose(0, 2, 1)).reshape(T, C)
