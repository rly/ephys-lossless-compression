"""Ratios and speeds of two builds of the deltazig C library and pcodec 12 on images and time series of images.

The 19 excerpts of scripts/fetch_images.py are cut into chunks: single images into the chunks in which their archive
stores them (OISST and ERA5, one whole image), and time series into 64 x 64 pixels over all dates, whose rows are the
dates. The ratio is over up to 16 chunks spread over each excerpt. Every chunk is decoded and compared with the input,
and pcodec at level 12 has the better of its sizes on the values in C order and transposed. The speeds are those of the
first chunk, with the configurations taking turns on one thread. There, pcodec has the values in C order for an image,
and those of each pixel together for a time series.

Usage: python scripts/image_compression.py BASE_LIBRARY NEW_LIBRARY [--uint16] [--no-timing]
           [--out results/image_compression.csv]

--uint16 gives the libraries the values of the excerpts without negative values as uint16. Writes one row per excerpt.
"""
import argparse
import csv
import platform
from pathlib import Path

import numpy as np
from chunk_timing import Pcodec, time_chunk

from elc import manifest
from elc.deltazig_library import OFF, Library

ROOT = Path(__file__).resolve().parents[1]
MOST_CHUNKS = 16
SHAPES = {"dem-alps": (512, 512), "dem-iowa": (512, 512), "goes-ir-disk": (226, 226), "goes-blue": (250, 250),
          "hls-B04": (256, 256), "hls-B08": (256, 256), "hls-B11": (256, 256), "s2-B04": (1024, 1024),
          "s2-B08": (1024, 1024), "s1-vv": (1024, 1024), "modis-ndvi": (512, 512), "sst": (720, 1440),
          "era5-t2m": (721, 1440), "era5-z500": (721, 1440), "era5-u10": (721, 1440), "goes-ir-time": (64, 64),
          "sst-time": (64, 64), "hls-red-time": (64, 64), "modis-ndvi-time": (64, 64)}
CONFIGURATIONS = ["base", "new", "no_predictor", "pcodec12"]
FIELDS = ["machine", "excerpt", "chunk_rows", "chunk_columns", "chunks", "base_commit", "new_commit",
          *(f"{c}_ratio" for c in CONFIGURATIONS), *(f"{c}_{d}_MBps" for d in ("decode", "encode") for c in CONFIGURATIONS)]


def chunks(name):
    """Up to 16 chunks of an excerpt, evenly spread. The first hour stands for an excerpt of ERA5."""
    a = np.load(manifest.data_dir() / "images" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    height, width = SHAPES[name]
    series = name.endswith("-time")
    corners = [(y, x) for y in range(0, a.shape[1] - height + 1, height) for x in range(0, a.shape[2] - width + 1, width)]
    for y, x in corners[::max(1, len(corners) // MOST_CHUNKS)][:MOST_CHUNKS]:
        part = a[:, y:y + height, x:x + width]
        yield np.ascontiguousarray(part.reshape(len(part), -1) if series else part[0])


def size(codec, x):
    chunk = codec.encode(x, np.empty(2 * x.nbytes + (1 << 16), np.uint8))
    decoded = np.empty_like(x)
    codec.decode(chunk, decoded)
    if not np.array_equal(decoded, x):
        raise AssertionError("a chunk differs after decoding")
    return len(chunk)


def measure(name, libraries, timing, uint16):
    series = name.endswith("-time")
    parts = list(chunks(name))
    if uint16:
        if min(x.min() for x in parts) < 0:
            return None
        parts = [x.astype(np.uint16) for x in parts]
    raw = sum(x.nbytes for x in parts)
    sizes = {c: sum(size(library, x) for x in parts) for c, library in libraries.items()}
    sizes["pcodec12"] = sum(min(size(Pcodec(transpose), x) for transpose in (False, True)) for x in parts)
    row = dict(machine=platform.machine(), excerpt=name, chunk_rows=parts[0].shape[0], chunk_columns=parts[0].shape[1],
               chunks=len(parts), base_commit=libraries["base"].commit, new_commit=libraries["new"].commit)
    row |= {f"{c}_ratio": round(raw / s, 4) for c, s in sizes.items()}
    if timing:
        x = parts[0]
        rounds = max(5, min(60, 30_000_000 // x.nbytes))
        for c, (_, encode, decode) in time_chunk(x, libraries | {"pcodec12": Pcodec(series)}, rounds).items():
            row |= {f"{c}_decode_MBps": round(x.nbytes / decode / 1e6), f"{c}_encode_MBps": round(x.nbytes / encode / 1e6)}
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base_library", type=Path)
    ap.add_argument("new_library", type=Path)
    ap.add_argument("--uint16", action="store_true")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "image_compression.csv")
    args = ap.parse_args(argv)
    libraries = {"base": Library(args.base_library), "new": Library(args.new_library),
                 "no_predictor": Library(args.new_library, predictor=OFF)}
    rows = []
    for name in SHAPES:
        row = measure(name, libraries, not args.no_timing, args.uint16)
        if row is None:
            continue
        rows.append(row)
        print(f"{name:16s} " + "  ".join(f"{row[f'{c}_ratio']:.3f} {row.get(f'{c}_decode_MBps', ''):>4}"
                                         for c in CONFIGURATIONS), flush=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    means = [len(rows) / sum(1 / r[f"{c}_ratio"] for r in rows) for c in CONFIGURATIONS]
    print("harmonic mean ratios: " + "  ".join(f"{c} {m:.3f}" for c, m in zip(CONFIGURATIONS, means)))
    if not args.no_timing:
        for c in CONFIGURATIONS[:3]:
            slower = sum(r[f"{c}_decode_MBps"] < r["pcodec12_decode_MBps"] for r in rows)
            print(f"{c}: decodes more slowly than pcodec 12 on {slower} of {len(rows)}")


if __name__ == "__main__":
    main()
