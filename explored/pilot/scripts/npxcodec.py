"""A lossless Neuropixels 1.0 codec: per-channel integer LPC, causal common-mode removal from the previous ADC slot,
and pcodec entropy coding of the residuals with one page per channel. Every chunk is decoded and compared with
the source, and every stored byte (residuals, LPC coefficients, gains, shapes) is counted.

Usage: npxcodec.py SEGS_DIR LIBNPXPRED [variant ...]
"""
import ctypes
import struct
import sys
import time
from pathlib import Path

import numpy as np
from numcodecs.pcodec import PCodec

SEGS, LIB = Path(sys.argv[1]), sys.argv[2]
CHUNK, NC = 30_000, 384
Q, GQ = 12, 6

adc = np.floor(np.arange(NC) / 24) * 2 + np.mod(np.arange(NC), 2)
slot = np.zeros(NC, dtype=int)
for a in np.unique(adc):
    slot[adc == a] = np.arange(12)
SLOT_CHANS = np.concatenate([np.flatnonzero(slot == s) for s in range(12)]).astype(np.int32)
SLOT_N = np.array([np.sum(slot == s) for s in range(12)], dtype=np.int32)

lib = ctypes.CDLL(LIB)
P_ = ctypes.c_void_p
lib.npx_residuals.argtypes = [P_, ctypes.c_int64, ctypes.c_int32, P_, ctypes.c_int32, ctypes.c_int32, P_, P_,
                              ctypes.c_int32, P_, P_]
lib.npx_decode.argtypes = [P_, ctypes.c_int64, ctypes.c_int32, P_, ctypes.c_int32, ctypes.c_int32, P_,
                           ctypes.c_int32, P_, P_, ctypes.c_int32, P_, P_]


def fit_lpc(x, order):
    coef = np.zeros((x.shape[1], order), dtype=np.int64)
    for c in range(x.shape[1]):
        s = x[:, c].astype(np.float64)
        X = np.stack([s[order - 1 - k:len(s) - 1 - k] for k in range(order)], axis=1)
        a = np.linalg.lstsq(X, s[order:], rcond=None)[0]
        coef[c] = np.clip(np.round(a * (1 << Q)), -32768, 32767)
    return coef


def encode(x, order, use_cm, pages):
    T, C = x.shape
    coef = fit_lpc(x, order) if order else np.zeros((C, 0), dtype=np.int64)
    r = np.empty((T, C), dtype=np.int64)
    m = np.empty((T, C), dtype=np.int64)
    lib.npx_residuals(x.ctypes.data, T, C, coef.ctypes.data, order, Q, SLOT_CHANS.ctypes.data,
                      SLOT_N.ctypes.data, 12, r.ctypes.data, m.ctypes.data)
    if use_cm:
        mf = m.astype(np.float64)
        g = (r * mf).sum(0) / np.maximum((mf * mf).sum(0), 1.0)
        gain = np.clip(np.round(g * (1 << GQ)), -128, 127).astype(np.int64)
    else:
        gain = np.zeros(C, dtype=np.int64)
    e = r - ((gain[None, :] * m + (1 << (GQ - 1))) >> GQ)
    codec = PCodec(level=8, delta_spec="none", equal_pages_up_to=pages)
    body = codec.encode(np.ascontiguousarray(e.T.astype(np.int32)))
    side = PCodec(level=8).encode(np.concatenate([coef.ravel(), gain]).astype(np.int32)) if (order or use_cm) else b""
    header = struct.pack("<IHBB", T, C, order, int(use_cm))
    return header + struct.pack("<I", len(side)) + side + body


def decode(buf, pages):
    T, C, order, use_cm = struct.unpack_from("<IHBB", buf, 0)
    (nside,) = struct.unpack_from("<I", buf, 8)
    side_b = buf[12:12 + nside]
    body = buf[12 + nside:]
    if nside:
        side = np.frombuffer(PCodec(level=8).decode(side_b), dtype=np.int32).astype(np.int64)
        coef = np.ascontiguousarray(side[:C * order].reshape(C, order))
        gain = np.ascontiguousarray(side[C * order:])
    else:
        coef = np.zeros((C, 0), dtype=np.int64)
        gain = np.zeros(C, dtype=np.int64)
    e = np.frombuffer(PCodec(level=8, delta_spec="none", equal_pages_up_to=pages).decode(body), dtype=np.int32)
    e = np.ascontiguousarray(e.reshape(C, T).T.astype(np.int64))
    x = np.empty((T, C), dtype=np.int16)
    r = np.empty((T, C), dtype=np.int64)
    lib.npx_decode(e.ctypes.data, T, C, coef.ctypes.data, order, Q, gain.ctypes.data, GQ, SLOT_CHANS.ctypes.data,
                   SLOT_N.ctypes.data, 12, x.ctypes.data, r.ctypes.data)
    return x


VARIANTS = {
    # name: (lpc order, common mode, pcodec page size)
    "pcodec 8 on x, channel-major (reference)": None,
    "pcodec 8 on x, page per channel": "diffpage",
    "LPC8, page per channel": (8, False, CHUNK),
    "LPC16, page per channel": (16, False, CHUNK),
    "LPC8 + causal CM, page per channel": (8, True, CHUNK),
    "LPC16 + causal CM, page per channel": (16, True, CHUNK),
    "LPC16 + causal CM, default pages": (16, True, 262144),
}
names = sys.argv[3:] or list(VARIANTS)
segs = sorted(SEGS.glob("*.npy"))
for name in names:
    v = VARIANTS[name]
    raw = comp = enc_t = dec_t = 0
    for seg in segs:
        x = np.load(seg)
        for i in range(0, x.shape[0], CHUNK):
            c = np.ascontiguousarray(x[i:i + CHUNK])
            t0 = time.perf_counter()
            if v is None:
                b = PCodec(level=8).encode(np.ascontiguousarray(c.T))
            elif v == "diffpage":
                cm_ = np.ascontiguousarray(c.T)
                b = PCodec(level=8, equal_pages_up_to=CHUNK).encode(cm_)
            else:
                b = encode(c, *v)
            t1 = time.perf_counter()
            if v is None:
                y = np.frombuffer(PCodec(level=8).decode(b), dtype=np.int16).reshape(c.shape[::-1]).T
            elif v == "diffpage":
                y = np.frombuffer(PCodec(level=8, equal_pages_up_to=CHUNK).decode(b),
                                  dtype=np.int16).reshape(c.shape[::-1]).T
            else:
                y = decode(b, v[2])
            t2 = time.perf_counter()
            assert np.array_equal(y, c), f"{name}: mismatch in {seg.stem} chunk {i // CHUNK}"
            raw += c.nbytes
            comp += len(b)
            enc_t += t1 - t0
            dec_t += t2 - t1
    print(f"{name:44s} ratio {raw / comp:.4f}  ({comp * 8 / (raw / 2):.3f} bits/sample)  "
          f"enc {raw / enc_t / 1e6:6.1f} MB/s  dec {raw / dec_t / 1e6:6.1f} MB/s", flush=True)
