"""Check the scale of the values in the Neuropixels 2.0 recording of the SpikeInterface Training Dataset (Zenodo
20726062) over the whole file: do they all lie on the grid of a 14-bit probe, and which codes occur, and how often?

    python explored/open_ephys_scale.py

Streams the 22.6 GB continuous.dat out of its zip archive (15 GB of downloads, about an hour) without keeping it,
counts every value of every channel, and writes explored/results/open_ephys_scale.json. notebooks/
open_ephys_np2_scale.ipynb explains the check, repeats it on the first seconds of the file, and reads this result.
"""
import io
import json
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

import np2_converters
from elc import extract, manifest

URL = "https://zenodo.org/api/records/20726062/files/M25_D23_2024-11-11_13-11-10_OF1.zip/content"
NODE = "M25_D23_2024-11-11_13-11-10_OF1/Record Node 109/"
RECORDING = NODE + "experiment1/recording1/"
MEMBER = RECORDING + "continuous/Neuropix-PXI-103.ProbeA/continuous.dat"
CHANNELS = 385  # 384 electrode channels and the sync channel
RATE = 30_000
UNIT = 0.195  # µV per stored integer (bit_volts in structure.oebin)
STEP = 1e6 / 2**14 / 80 / UNIT  # 3.91251 stored integers per code of a 14-bit probe with a gain of 80
REQUEST = 12 << 20
OFFSET = 1 << 15


def archive():
    return zipfile.ZipFile(io.BufferedReader(extract.RangeFile(URL), 1 << 20))


def stream(info, workers=1):
    """The decompressed bytes of a deflated member, from its start, downloaded in `workers` parallel requests."""
    header = extract.polite_range(URL, info.header_offset, info.header_offset + 30)
    data = info.header_offset + 30 + sum(struct.unpack("<HH", header[26:30]))
    spans = iter([(data + o, data + min(o + REQUEST, info.compress_size)) for o in range(0, info.compress_size, REQUEST)])
    inflate = zlib.decompressobj(-15)
    pool = ThreadPoolExecutor(workers)
    try:
        queue = [pool.submit(extract.polite_range, URL, *s) for s in islice(spans, workers)]
        while queue:
            block = queue.pop(0).result()
            queue += [pool.submit(extract.polite_range, URL, *s) for s in islice(spans, 1)]
            yield inflate.decompress(block)
    finally:
        pool.shutdown(cancel_futures=True)


def codes(values):
    """The code of each stored value, and whether round(code * STEP) gives that value."""
    k = np.round(np.asarray(values) / STEP).astype(np.int64)
    return k, np.abs(k * STEP - values) <= 0.5


def count():
    """Histogram of every channel, sums of squared differences between consecutive samples by minute, rows, CRC match."""
    with archive() as z:
        info = z.getinfo(MEMBER)
    rows = info.file_size // (2 * CHANNELS)
    minute = 60 * RATE
    hist = np.zeros((CHANNELS, 1 << 16), np.int64)
    squares = np.zeros((CHANNELS, rows // minute + 1))
    done, rest, crc, last = 0, b"", 0, None
    for block in stream(info, workers=12):
        crc = zlib.crc32(block, crc)
        block = rest + block
        n = len(block) // (2 * CHANNELS)
        rest = block[n * 2 * CHANNELS:]
        if n == 0:
            continue
        x = np.frombuffer(block[:n * 2 * CHANNELS], "<i2").reshape(n, CHANNELS).T.astype(np.int64)
        for c in range(CHANNELS):
            hist[c] += np.bincount(x[c] + OFFSET, minlength=1 << 16)
        d = np.diff(x, axis=1, prepend=x[:, :1] if last is None else last)
        parts = np.arange(done, done + n) // minute
        for m in range(parts[0], parts[-1] + 1):
            squares[:, m] += (d[:, parts == m] ** 2).sum(1)
        last, done = x[:, -1:], done + n
    return hist, squares, done, crc == info.CRC and done == rows


def summarize(hist, squares, rows, complete):
    hist, squares = hist[:CHANNELS - 1], squares[:CHANNELS - 1]  # without the sync channel
    v = np.arange(-OFFSET, OFFSET)
    k, fits = codes(v)
    occurs = hist > 0
    low, high = (np.array([f(k[o]) for o in occurs]) for f in (np.min, np.max))
    near = np.abs(k) <= np2_converters.SPAN + 4
    counts = np.bincount(k[near] + np2_converters.SPAN + 4, weights=hist[:, near].sum(0)).astype(np.int64)
    rare = np2_converters.rare_codes(counts)
    sd = np.median(np.sqrt(squares[:, :-1] / (60 * RATE)), axis=0) / STEP  # whole minutes, median channel
    return dict(samples=int(rows), channels=int(hist.shape[0]), complete_and_crc_matches=bool(complete), step=round(STEP, 5),
                values=int(hist.sum()), values_off_the_grid=int(hist[:, ~fits].sum()),
                lowest_code=int(low.min()), highest_code=int(high.max()),
                values_at_highest_code=int(hist[:, k == high.max()].sum()),
                channels_at_highest_code=int((high == high.max()).sum()),
                rare_codes=" ".join(map(str, rare)),
                values_outside_12_bits=int(hist[:, (k < -2048) | (k > 2047)].sum()),
                diff_std_codes=round(float(np.median(np.sqrt(squares.sum(1) / (rows - 1)))) / STEP, 2),
                diff_std_codes_by_minute=[round(float(sd.min()), 2), round(float(sd.max()), 2)])


def main():
    out = manifest.REPO / "explored" / "results" / "open_ephys_scale.json"
    result = summarize(*count())
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
