"""Compare lossless codings of windows of two-photon movies, to see which of deltazig's steps suit imaging data.

Each movie window is a (frames, height, width) array of uint16 or int16 values streamed from DANDI and kept in
data/imaging/ (see MOVIES). Each chunk of T frames is encoded as a two-dimensional array of T rows of height x width
columns by:

- the deltazig C library with the trial of the mode (the time difference, then a Haar transform of the flattened
  frame), in mode 0 alone and in mode 1 alone;
- an emulation of a separable two-dimensional Haar transform of each frame (section 5.1 of deltazig's SPEC.md along
  the width, then along the height, modulo 2^16), followed by deltazig in mode 0, which takes the time difference;
- emulations of coding without the time difference: each tile is replaced by its prefix sums over time modulo 2^16,
  so that deltazig's time difference gives back the tile, either of the values or of their two-dimensional Haar
  transform. The values are still zigzagged, as deltazig zigzags its differences;
- pcodec at level 8 on the chunk in pixel-major order, so that each pixel's time series is contiguous.

Each frame is also encoded alone by JPEG-LS, JPEG XL (lossless), JPEG 2000 (reversible) and PNG at level 9, which
appear in the results with a chunk of one frame. int16 frames are given to them as uint16 with 32768 added, modulo
2^16. deltazig and the Haar transform act on the values modulo 2^16, so int16 values are passed to them as the uint16
values with the same bits, and pcodec is given the values in their own type.

Every encoded chunk is decoded and compared with its input, and the two-dimensional Haar emulation is inverted and
compared with the frames. Times are for one thread and include the allocation of each output buffer. The times of the
emulations exclude the transforms, which are written in NumPy. The script needs imagecodecs, which is in
environment.yml but not among the package's dependencies.

Usage: python explored/imaging_modes.py [--movies ID ...] [--frames T ...] [--out explored/results/imaging_modes.csv]
"""
import argparse
import csv
import time
from pathlib import Path

import h5py
import imagecodecs
import numpy as np
import pcodec
import remfile

from elc import deltazig_c

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "imaging"
ASSET_URL = "https://api.dandiarchive.org/api/assets/{}/download/"

# Each window is (frames, rows, columns) of the dataset, as half-open ranges.
MOVIES = {
    # Allen Brain Observatory Visual Coding, motion corrected.
    "allen-vc-593438037": dict(dandiset="000728", asset="86528953-f724-4fca-933d-5936e7f50404",
                               path="sub-581739586/sub-581739586_ses-593438037-StimC2_ophys.nwb",
                               dataset="acquisition/MotionCorrectedTwoPhotonSeries/data",
                               window=((0, 7175), (200, 325), (175, 300))),
    # Mesoscale two-photon imaging of the mouse olfactory bulb, raw.
    "mesoscale-001170-sub124": dict(dandiset="001170", asset="07eaf0c2-6ae8-4e7e-ad32-f5996cf74414",
                                    path="sub-124/sub-124_ses-3_behavior+ophys.nwb",
                                    dataset="acquisition/two_photon_series_FOV1_channel1/data",
                                    window=((8200, 9266), (0, 120), (0, 508))),
    # jGCaMP8m in mouse V1 with cell-attached recordings, registered.
    "gcamp8m-000168-cell08": dict(dandiset="000168", asset="0cea0f66-69a7-48ea-af55-d90ee0815988",
                                  path="jGCaMP8m/jGCaMP8m_ANM479115_cell08.nwb",
                                  dataset="acquisition/Registered movie 0/data",
                                  window=((0, 1296), (0, 512), (0, 128))),
    # MICrONS two-photon functional imaging, raw.
    "microns-000402-scan9": dict(dandiset="000402", asset="437a0cb0-41ae-4e7b-b046-1b3c47176e25",
                                 path="sub-17797/sub-17797_ses-4-scan-9_behavior+image+ophys.nwb",
                                 dataset="acquisition/TwoPhotonSeries1/data",
                                 window=((0, 2115), (60, 180), (150, 270))),
}
FRAME_CODERS = {
    "JPEG-LS": lambda f: imagecodecs.jpegls_encode(f),
    "JPEG XL lossless": lambda f: imagecodecs.jpegxl_encode(f, lossless=True),
    "JPEG 2000 reversible": lambda f: imagecodecs.jpeg2k_encode(f, reversible=True),
    "PNG level 9": lambda f: imagecodecs.png_encode(f, level=9),
}
FIELDS = ["movie", "dandiset", "dtype", "frames", "height", "width", "chunk_frames", "chunks", "coding", "block_rows",
          "raw_bytes", "encoded_bytes", "encode_s", "decode_s", "deltazig_commit"]


def movie(name):
    """The window of a movie, streamed from DANDI on first use and read from data/imaging/ after that."""
    path = DATA / f"{name}.npy"
    if not path.exists():
        m = MOVIES[name]
        (t0, t1), (y0, y1), (x0, x1) = m["window"]
        with h5py.File(remfile.File(ASSET_URL.format(m["asset"])), "r") as f:
            x = f[m["dataset"]][t0:t1, y0:y1, x0:x1]
        DATA.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return np.load(path)


def haar_levels(n):
    """The lengths that the levels of section 5.1 of deltazig's SPEC.md act on, for a row of n values."""
    levels = []
    while n >= 2:
        levels.append(n)
        n = n // 2 + n % 2
    return levels


def haar_axis(a, axis):
    """The integer Haar transform of section 5.1 of deltazig's SPEC.md along one axis of a uint16 array, modulo 2^16."""
    a = np.moveaxis(a.copy(), axis, -1)
    for n in haar_levels(a.shape[-1]):
        m = n // 2
        e = a[..., 0:2 * m:2]
        o = a[..., 1:2 * m:2]
        h = o - e
        low = e + (h.view(np.int16) >> 1).view(np.uint16)
        rest = a[..., n - 1:n] if n % 2 else a[..., 0:0]
        a[..., :n] = np.concatenate([low, rest, h], axis=-1)
    return np.moveaxis(a, -1, axis)


def inverse_haar_axis(a, axis):
    a = np.moveaxis(a.copy(), axis, -1)
    for n in reversed(haar_levels(a.shape[-1])):
        m = n // 2
        low = a[..., :m]
        h = a[..., n - m:n]
        e = low - (h.view(np.int16) >> 1).view(np.uint16)
        out = np.empty(a.shape[:-1] + (n,), dtype=a.dtype)
        out[..., 0:2 * m:2] = e
        out[..., 1:2 * m:2] = h + e
        if n % 2:
            out[..., n - 1] = a[..., m]
        a[..., :n] = out
    return np.moveaxis(a, -1, axis)


def tile_prefix_sums(x, block_rows):
    """Prefix sums over time modulo 2^16 within each tile, which deltazig's time difference undoes."""
    out = np.empty_like(x)
    for start in range(0, x.shape[0], block_rows):
        out[start:start + block_rows] = np.cumsum(x[start:start + block_rows], axis=0, dtype=np.uint16)
    return out


def timed(f, *args):
    start = time.perf_counter()
    result = f(*args)
    return result, time.perf_counter() - start


def measure(name, lengths, commit):
    native = movie(name)
    assert native.dtype in (np.uint16, np.int16) and native.ndim == 3
    values = native.view(np.uint16)
    images = values if native.dtype == np.uint16 else values ^ np.uint16(0x8000)
    frames, height, width = values.shape
    base = dict(movie=name, dandiset=MOVIES[name]["dandiset"], dtype=str(native.dtype), frames=frames, height=height,
                width=width)
    haar = haar_axis(haar_axis(values, 2), 1)
    assert np.array_equal(inverse_haar_axis(inverse_haar_axis(haar, 1), 2), values)

    rows = []
    for coding, encode in FRAME_CODERS.items():
        total, seconds = 0, 0.0
        for t in range(frames):
            encoded, s = timed(encode, images[t])
            assert np.array_equal(imagecodecs.imread(encoded), images[t]), coding
            total += len(encoded)
            seconds += s
        rows.append(dict(base, chunk_frames=1, chunks=frames, coding=coding, block_rows="", raw_bytes=values.nbytes,
                         encoded_bytes=total, encode_s=seconds, decode_s="", deltazig_commit=""))

    for length in lengths:
        count = frames // length
        totals = {}
        for c in range(count):
            x = values[c * length:(c + 1) * length].reshape(length, height * width)
            hx = haar[c * length:(c + 1) * length].reshape(length, height * width)
            block_rows = deltazig_c.recommended_block_rows(x.shape, x.dtype)
            variants = {
                "deltazig, trial of the mode": (x, deltazig_c.MODE_TRIAL),
                "deltazig, mode 0": (x, 0),
                "deltazig, mode 1": (x, 1),
                "emulated 2-D Haar, then mode 0": (hx, 0),
                "emulated no time difference": (tile_prefix_sums(x, block_rows), 0),
                "emulated 2-D Haar, no time difference": (tile_prefix_sums(hx, block_rows), 0),
            }
            for coding, (v, mode) in variants.items():
                encoded, enc_s = timed(deltazig_c.encode, v, mode, block_rows)
                decoded, dec_s = timed(deltazig_c.decode, encoded, v.shape, v.dtype)
                assert np.array_equal(decoded, v), coding
                t = totals.setdefault(coding, [0, 0.0, 0.0, block_rows, commit])
                t[0] += len(encoded)
                t[1] += enc_s
                t[2] += dec_s
            pixel_major = np.ascontiguousarray(native[c * length:(c + 1) * length].reshape(length, -1).T).ravel()
            encoded, enc_s = timed(pcodec.standalone.simple_compress, pixel_major,
                                   pcodec.ChunkConfig(compression_level=8))
            decoded, dec_s = timed(pcodec.standalone.simple_decompress, encoded)
            assert np.array_equal(decoded, pixel_major)
            t = totals.setdefault("pcodec level 8, pixel-major", [0, 0.0, 0.0, "", ""])
            t[0] += len(encoded)
            t[1] += enc_s
            t[2] += dec_s
        for coding, (total, enc_s, dec_s, block_rows, dz_commit) in totals.items():
            rows.append(dict(base, chunk_frames=length, chunks=count, coding=coding, block_rows=block_rows,
                             raw_bytes=count * length * height * width * 2, encoded_bytes=total, encode_s=enc_s,
                             decode_s=dec_s, deltazig_commit=dz_commit))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--movies", nargs="+", default=list(MOVIES), choices=list(MOVIES))
    parser.add_argument("--frames", nargs="+", type=int, default=[16, 64, 256, 1024])
    parser.add_argument("--out", type=Path, default=ROOT / "explored" / "results" / "imaging_modes.csv")
    args = parser.parse_args()
    commit = deltazig_c.versions()["deltazig_commit"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for name in args.movies:
            for row in measure(name, args.frames, commit):
                writer.writerow(row)
                print(f"{row['movie']:<24} {row['chunk_frames']:>5} {row['coding']:<38} "
                      f"ratio {row['raw_bytes'] / row['encoded_bytes']:.3f}", flush=True)


if __name__ == "__main__":
    main()
