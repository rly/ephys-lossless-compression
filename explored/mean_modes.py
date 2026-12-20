"""The mean-reference modes (TIME_MEAN and TIME_SLOT_MEAN) of the deltazig Blosc2 filter of blosc2-deltazig on every
recording, next to the filter's plain difference and its sampled choice between the plain difference and the Haar mode.

All configurations use the Blosc2 filter with zstd level 1, a byte shuffle, and blocks of up to 2000 samples by all
channels, with the deltazig mode fixed to TIME, TIME_MEAN or TIME_SLOT_MEAN, or chosen by blosc2_deltazig.ModeSampler
from two modes (TIME, TIME_HAAR) or from all four, trying them on the first of every 64 chunks of a segment. Every
segment is compressed in one-second chunks, which are decoded, compared with the original and timed as in
python -m elc.run, and the ratio and speeds of each recording are written.

Usage: python explored/mean_modes.py [recording ID ...] [--out explored/results/mean_modes.csv]
"""
import argparse
import csv
from pathlib import Path

from dataclasses import dataclass
from typing import Callable

import blosc2_deltazig as bd
import numpy as np

from elc import manifest
from elc.codecs import _b2_decode, blosc2_codec
from elc.run import timed

ROOT = Path(__file__).resolve().parents[1]
F, DZ = bd.Filter, bd.Deltazig


@dataclass
class Indexed:
    """A configuration whose encoder takes the index of the chunk in its segment, which ModeSampler needs."""
    name: str
    encode: Callable    # (chunk, index) -> bytes
    decode: Callable    # (bytes, shape, dtype) -> array


def run_chunked(codec, x, rows):
    """Encodes and decodes each chunk of a segment as elc.run.run_chunked does, passing the chunk's index to
    configurations that take it."""
    n = x.shape[0] // rows
    nbytes = enc_s = dec_s = 0
    for i in range(n):
        c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
        b, te = timed(codec.encode, c, i) if isinstance(codec, Indexed) else timed(codec.encode, c)
        y, td = timed(codec.decode, b, c.shape, c.dtype)
        if not np.array_equal(y, c):
            raise AssertionError(f"{codec.name}: chunk {i} differs after decoding")
        nbytes += len(b)
        enc_s += te
        dec_s += td
    return n, nbytes, enc_s, dec_s


def blocks(shape):
    return bd.time_blocks(shape)


def sampled(name, modes):
    sampler = bd.ModeSampler(64, modes)

    def enc(x, index):
        return sampler.encode(index, x, blocks(x.shape), filters=(F.DELTAZIG, F.SHUFFLE), codec=bd.Codec.ZSTD, clevel=1)
    return Indexed(name=name, encode=enc, decode=_b2_decode)


def configurations():
    fixed = lambda name, mode: blosc2_codec(name, "", (F.DELTAZIG, F.SHUFFLE), 1, blocks, filters_meta=(mode,),
                                            family="deltazig")
    return [fixed("deltazig", DZ.TIME), sampled("deltazig-sampled", (DZ.TIME, DZ.TIME_HAAR)),
            fixed("deltazig-mean", DZ.TIME_MEAN), fixed("deltazig-slotmean", DZ.TIME_SLOT_MEAN),
            sampled("deltazig-sampled4", (DZ.TIME, DZ.TIME_HAAR, DZ.TIME_MEAN, DZ.TIME_SLOT_MEAN))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="*")
    ap.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "mean_modes.csv")
    a = ap.parse_args()
    out = []
    for rec in manifest.load():
        if a.recordings and rec.id not in a.recordings:
            continue
        for codec in configurations():
            raw = nbytes = es = ds = 0
            for path in rec.segment_paths():
                if not path.exists():
                    continue
                x = np.load(path)
                k, nb, e, d = run_chunked(codec, x, rec.chunk_samples)
                raw += k * rec.chunk_samples * x.shape[1] * x.dtype.itemsize
                nbytes += nb
                es += e
                ds += d
            if raw:
                out.append(dict(recording=rec.id, group=rec.group, codec=codec.name, ratio=round(raw / nbytes, 4),
                                encode_mb_s=round(raw / es / 1e6, 1), decode_mb_s=round(raw / ds / 1e6, 1)))
                print(f"{rec.id:28s} {codec.name:18s} {raw / nbytes:6.3f} {raw / es / 1e6:7.0f} {raw / ds / 1e6:7.0f}",
                      flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
