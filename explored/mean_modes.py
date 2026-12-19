"""deltazig's mean-reference modes (TIME_MEAN and TIME_SLOT_MEAN) on every recording, next to deltazig and its
sampled choice between the plain difference and the Haar mode.

The configurations are those of the benchmark's deltazig (zstd level 1, a byte shuffle, blocks of up to 2000 samples
by all channels), with the deltazig mode fixed to TIME_MEAN or TIME_SLOT_MEAN, or chosen by blosc2_deltazig.ModeSampler
from two modes (TIME, TIME_HAAR) or from all four, trying them on the first of every 64 chunks of a segment. Every
segment is compressed in one-second chunks and decoded, and the ratio and speeds of each recording are written.

Usage: python explored/mean_modes.py [recording ID ...] [--out explored/results/mean_modes.csv]
"""
import argparse
import csv
from pathlib import Path

import blosc2_deltazig as bd
import numpy as np

from elc import manifest
from elc.codecs import Codec, blosc2_codec, _b2_decode
from elc.run import run_chunked

ROOT = Path(__file__).resolve().parents[1]
F, DZ = bd.Filter, bd.Deltazig


def blocks(shape):
    return bd.time_blocks(shape)


def sampled(name, modes):
    sampler = bd.ModeSampler(64, modes)

    def enc(x, index):
        return sampler.encode(index, x, blocks(x.shape), filters=(F.DELTAZIG, F.SHUFFLE), codec=bd.Codec.ZSTD, clevel=1)
    return Codec(name=name, family="deltazig", description="", encode_indexed=enc, decode=_b2_decode, params={})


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
