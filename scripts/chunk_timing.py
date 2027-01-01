"""Time builds of the deltazig C library and pcodec 12 on one-second chunks, in turn on one thread.

From each segment, the one-second chunk that starts 5 seconds into it is encoded and decoded by the base build, by the
new build with its value maps and predictor, the same with checksums, without its predictor (the default of the library
since commit 64ea12f) and with the predictor in every tile, and by
pcodec at level 12 on the values of each channel together. The configurations take turns within each round, and every
decoded chunk is compared with the input. The times of pcodec include its transpose. With --channels N, only channels
96 to 95 + N are used, as a stand-in for chunks of fewer channels.

Usage: python scripts/chunk_timing.py BASE_LIBRARY NEW_LIBRARY [--recordings ID ...] [--positions 0.5 ...]
           [--channels N ...] [--rounds 5] [--out results/chunk_timing.csv]

Writes one row per chunk, number of channels and configuration, with the size and the median times. For each number of
channels it prints, over the recordings, the harmonic mean ratio, the median speeds, and the range of the decoding speed
relative to pcodec.
"""
import argparse
import csv
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pcodec import ChunkConfig, standalone

from elc import manifest
from elc.deltazig_library import OFF, ON, Library
from elc.extract import segments

ROOT = Path(__file__).resolve().parents[1]
START_SECOND = 5
FIRST_CHANNEL = 96
FIELDS = ["machine", "recording", "position", "channels", "raw_bytes", "configuration", "commit", "bytes", "encode_s",
          "decode_s"]


class Pcodec:
    """pcodec at level 12, on the transposed values of a chunk or on the values in C order."""
    commit = None

    def __init__(self, transpose=True):
        self.transpose = transpose

    def encode(self, x, out):
        values = np.ascontiguousarray(x.T) if self.transpose else x
        return standalone.simple_compress(values.ravel(), ChunkConfig(compression_level=12))

    def decode(self, chunk, out):
        if self.transpose:
            out[...] = standalone.simple_decompress(chunk).reshape(out.shape[::-1]).T
        else:
            standalone.simple_decompress_into(chunk, out.reshape(-1))


def time_chunk(x, configurations, rounds):
    """The size, and the median times to encode and to decode, of each configuration."""
    out, decoded = np.ones(2 * x.nbytes + (1 << 16), np.uint8), np.ones_like(x)
    sizes, encode, decode = {}, defaultdict(list), defaultdict(list)
    for _ in range(rounds):
        for name, codec in configurations.items():
            start = time.perf_counter()
            chunk = codec.encode(x, out)
            encode[name].append(time.perf_counter() - start)
            decoded[...] = 0
            start = time.perf_counter()
            codec.decode(chunk, decoded)
            decode[name].append(time.perf_counter() - start)
            if not np.array_equal(decoded, x):
                raise AssertionError(f"{name}: the chunk differs after decoding")
            sizes[name] = len(chunk)
    return {name: (sizes[name], statistics.median(encode[name]), statistics.median(decode[name])) for name in sizes}


def summarize(rows):
    """Each recording's chunks are added up first, so that every recording counts once."""
    totals = defaultdict(lambda: np.zeros(4))
    for r in rows:
        totals[r["channels"], r["configuration"], r["recording"]] += [r["raw_bytes"], r["bytes"], r["encode_s"],
                                                                      r["decode_s"]]
    for channels in dict.fromkeys(r["channels"] for r in rows):
        recordings = list(dict.fromkeys(r["recording"] for r in rows if r["channels"] == channels))
        print(f"\n{channels} channels, {len(recordings)} recordings: ratio, decoding and encoding in MB/s, decoding "
              "relative to pcodec 12")
        reference = np.array([totals[channels, "pcodec12", name] for name in recordings])
        for configuration in dict.fromkeys(r["configuration"] for r in rows):
            t = np.array([totals[channels, configuration, name] for name in recordings])
            relative = reference[:, 3] / t[:, 3]
            print(f"  {configuration:14s} {len(t) / np.sum(t[:, 1] / t[:, 0]):6.3f} "
                  f"{np.median(t[:, 0] / t[:, 3]) / 1e6:6.0f} {np.median(t[:, 0] / t[:, 2]) / 1e6:6.0f}   "
                  f"{relative.min():.2f} to {relative.max():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_library", type=Path)
    ap.add_argument("new_library", type=Path)
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: every Neuropixels AP band)")
    ap.add_argument("--positions", type=float, nargs="*", default=[0.5], help="segments to use (default: 0.5)")
    ap.add_argument("--channels", type=int, nargs="*", default=[0], help="numbers of channels (default: all channels)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--machine", default=platform.machine(), help="name of the processor, for the output")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "chunk_timing.csv")
    args = ap.parse_args(argv)
    configurations = {"base": Library(args.base_library), "new": Library(args.new_library),
                      "checksum": Library(args.new_library, checksum=ON),
                      "no_predictor": Library(args.new_library, predictor=OFF),
                      "predictor": Library(args.new_library, predictor=ON), "pcodec12": Pcodec()}
    recordings = manifest.select(args.recordings)
    if not args.recordings:
        recordings = [r for r in recordings if "Neuropixels" in r.probe and r.band != "lf"]
    rows = []
    for rec in recordings:
        for position, segment in segments(rec):
            if position not in args.positions:
                continue
            first = int(START_SECOND * rec.rate)
            second = segment[first:first + int(rec.rate)]
            for channels in args.channels:
                x = np.ascontiguousarray(second[:, FIRST_CHANNEL:FIRST_CHANNEL + channels] if channels else second)
                for name, (size, encode, decode) in time_chunk(x, configurations, args.rounds).items():
                    rows.append(dict(machine=args.machine, recording=rec.id, position=position, channels=x.shape[1],
                                     raw_bytes=x.nbytes, configuration=name, commit=configurations[name].commit,
                                     bytes=size, encode_s=encode, decode_s=decode))
        print(rec.id, flush=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(r | dict(encode_s=f"{r['encode_s']:.6f}", decode_s=f"{r['decode_s']:.6f}") for r in rows)
    summarize(rows)


if __name__ == "__main__":
    main()
