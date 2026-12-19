"""Measure deltazig's transform with zstd level 1 outside Blosc2, to separate what Blosc2 adds to the ratio and speed.

Each one-second chunk of a recording's middle segment is transformed as deltazig does without the Haar mode (each
channel's difference from its previous sample, wrapping at 16 bits, then zigzag coding) and compressed in four ways:

- interleaved: the 16-bit values as they are, with zstd level 1;
- shuffled: all high bytes of the chunk followed by all low bytes, as one zstd level 1 stream;
- two streams: the high bytes and the low bytes as two separate zstd level 1 streams;
- deltazig: Blosc2 with deltazig (time difference alone), shuffle and zstd level 1, in blocks from
  blosc2_deltazig.time_blocks, as in the benchmark's deltazig configuration.

Every transformed chunk is checked to invert to the original, and every Blosc2 chunk to decode to it. Decoding is timed
for the interleaved stream, the two streams (zstd alone, without the unshuffle or the inverse transform), the inverse
transform in NumPy, and deltazig in Blosc2 (everything), each as the faster of two runs on one thread.

Usage: python explored/plain_zstd.py [--recordings ID ...] [--out explored/results/plain_zstd.csv]
"""
import argparse
import csv
import time
from pathlib import Path

import blosc2_deltazig as bd
import numpy as np
from numcodecs import Zstd

from elc import manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ["ibl-zad025-ap", "jazayeri-perle-ap", "ibl-cshl047-lf", "buzsaki-cgm32-128", "allen-vbn-1044385384-ap",
              "frank-wilbur-512"]
FIELDS = ["group", "recording", "chunks", "raw_bytes", "interleaved_bytes", "shuffled_bytes", "two_streams_bytes",
          "deltazig_bytes", "decode_s_interleaved", "decode_s_two_streams", "decode_s_numpy_inverse", "decode_s_deltazig"]
ZSTD = Zstd(level=1)


def fastest(f, *args):
    best = None
    for _ in range(2):
        t0 = time.perf_counter()
        out = f(*args)
        t = time.perf_counter() - t0
        best = t if best is None else min(best, t)
    return out, best


def forward(x):
    d = np.diff(x, axis=0, prepend=np.zeros((1, x.shape[1]), x.dtype))       # wraps at 16 bits
    return ((d << 1) ^ (d >> 15)).view(np.uint16)


def inverse(u):
    d = (u >> 1).astype(np.int16) ^ -(u & 1).astype(np.int16)
    return np.cumsum(d, axis=0, dtype=np.int16)


def measure(rec):
    x = np.load(rec.segment_paths()[len(rec.positions) // 2])
    if x.dtype != np.int16:
        raise ValueError(f"{rec.id}: dtype {x.dtype}")
    rows = rec.chunk_samples
    r = dict.fromkeys(FIELDS[2:], 0)
    for i in range(x.shape[0] // rows):
        c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
        u = forward(c)
        y, t = fastest(inverse, u)
        if not np.array_equal(y, c):
            raise AssertionError(f"{rec.id} chunk {i}: the inverse transform differs")
        b = u.view(np.uint8).reshape(-1, 2)
        lo, hi = np.ascontiguousarray(b[:, 0]), np.ascontiguousarray(b[:, 1])
        inter = ZSTD.encode(u.tobytes())
        streams = [ZSTD.encode(hi.tobytes()), ZSTD.encode(lo.tobytes())]
        frame = bd.encode_chunk(c, bd.time_blocks(c.shape), filters_meta=[bd.Deltazig.TIME, 0])
        y, td = fastest(bd.decode_chunk, frame, c.shape, c.dtype)
        if not np.array_equal(y, c):
            raise AssertionError(f"{rec.id} chunk {i}: deltazig decodes differently")
        r["chunks"] += 1
        r["raw_bytes"] += c.nbytes
        r["interleaved_bytes"] += len(inter)
        r["shuffled_bytes"] += len(ZSTD.encode(np.concatenate([hi, lo]).tobytes()))
        r["two_streams_bytes"] += sum(len(s) for s in streams)
        r["deltazig_bytes"] += len(frame)
        r["decode_s_interleaved"] += fastest(ZSTD.decode, inter)[1]
        r["decode_s_two_streams"] += sum(fastest(ZSTD.decode, s)[1] for s in streams)
        r["decode_s_numpy_inverse"] += t
        r["decode_s_deltazig"] += td
    return dict(group=rec.group, recording=rec.id, **r)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=RECORDINGS)
    ap.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "plain_zstd.csv")
    a = ap.parse_args()
    out = [measure(rec) for rec in manifest.select(a.recordings)]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {a.out.relative_to(ROOT)}")
    print(f"{'recording':26s} ratio: interleaved shuffled two-streams deltazig | decode MB/s: interleaved two-streams "
          f"numpy-inverse deltazig")
    for r in out:
        raw = r["raw_bytes"]
        ratio = [raw / r[k] for k in ("interleaved_bytes", "shuffled_bytes", "two_streams_bytes", "deltazig_bytes")]
        speed = [raw / r[k] / 1e6 for k in FIELDS[-4:]]
        print(f"{r['recording']:26s} " + " ".join(f"{v:6.3f}" for v in ratio) + " | " +
              " ".join(f"{v:6.0f}" for v in speed))


if __name__ == "__main__":
    main()
