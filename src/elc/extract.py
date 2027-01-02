"""Download the benchmark segments by streaming only the needed byte ranges or chunks from the archives.

    python -m elc.extract [recording ids ...]

Each segment is saved as an int16 .npy file of shape (samples, channels), with a JSON sidecar that records
where it came from and the SHA-256 of its bytes.
"""
import argparse
import hashlib
import io
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib

import h5py
import numcodecs
import numpy as np
import remfile
import wavpack_numcodecs  # noqa: F401  (registers the WavPack codec with numcodecs)

from . import manifest

ZIP_STEP = 1 << 26  # bytes to request at a time from a deflated zip member
DANDI_DOWNLOAD = "https://api.dandiarchive.org/api/assets/{asset}/download/"


def sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Length"])


def http_range(url: str, start: int, stop: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    if len(data) != stop - start:
        raise IOError(f"short read from {url}: {len(data)} of {stop - start} bytes")
    return data


def http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=600) as r:
        return r.read()


def starts(n_rows: int, rec: manifest.Recording) -> list[int]:
    """First row of each segment: `start` if the manifest gives it, else the given fractions of the recording."""
    n = rec.segment_samples
    if n_rows < n:
        raise ValueError(f"{rec.id}: recording has {n_rows} rows, fewer than one segment ({n})")
    if rec.start is not None:
        if rec.start + n > n_rows:
            raise ValueError(f"{rec.id}: segment at row {rec.start} runs past the end ({n_rows} rows)")
        return [rec.start]
    return [min(int(n_rows * p), n_rows - n) for p in rec.positions]


def extract_dandi(rec: manifest.Recording):
    url = DANDI_DOWNLOAD.format(asset=rec.asset)
    with h5py.File(remfile.File(url), "r") as f:
        d = f[rec.series]["data"]
        if d.dtype != np.int16 or d.ndim != 2:
            raise ValueError(f"{rec.id}: expected 2D int16 data, found {d.dtype} {d.shape}")
        conversion = float(d.attrs.get("conversion", 1.0))
        c0, c1 = rec.channel_range if rec.channel_range else (0, d.shape[1])
        for pos, s in zip(rec.positions, starts(d.shape[0], rec)):
            yield pos, s, d.shape, d[s:s + rec.segment_samples, c0:c1], dict(conversion=conversion, source_chunks=d.chunks,
                                                                              channel_range=[c0, c1])


def extract_s3(rec: manifest.Recording):
    c = rec.channels
    c0, c1 = rec.channel_range if rec.channel_range else (0, c)
    info = dict(channel_range=[c0, c1]) if rec.channel_range else {}
    n_rows = http_size(rec.url) // (2 * c)
    for pos, s in zip(rec.positions, starts(n_rows, rec)):
        buf = http_range(rec.url, 2 * c * s, 2 * c * (s + rec.segment_samples))
        x = np.frombuffer(buf, dtype="<i2").reshape(-1, c)
        yield pos, s, (n_rows, c), x[:, c0:c1], info


def extract_zarr(rec: manifest.Recording):
    """Segments of a 2D int16 zarr v2 array at `rec.url`, read one stored chunk of all channels at a time."""
    za = json.loads(http_get(rec.url + "/.zarray"))
    shape, chunks = za["shape"], za["chunks"]
    if za["zarr_format"] != 2 or za["dtype"] != "<i2" or len(shape) != 2 or za["order"] != "C":
        raise ValueError(f"{rec.id}: expected a 2D C-order <i2 zarr v2 array, found {za}")
    if chunks[1] != shape[1] or za.get("filters"):
        raise ValueError(f"{rec.id}: expected chunks that span all channels and no filters, found {za}")
    codec = numcodecs.get_codec(za["compressor"])
    sep = za.get("dimension_separator", ".")
    rows = chunks[0]

    def chunk(i: int) -> np.ndarray:
        b = codec.decode(http_get(f"{rec.url}/{i}{sep}0"))
        return np.frombuffer(b, dtype="<i2").reshape(chunks)

    n = rec.segment_samples
    for pos, s in zip(rec.positions, starts(shape[0], rec)):
        first, last = s // rows, (s + n - 1) // rows
        x = np.concatenate([chunk(i) for i in range(first, last + 1)])[s - first * rows:s - first * rows + n]
        yield pos, s, tuple(shape), x, dict(source_chunks=chunks, compressor=za["compressor"])


def politely(get, *args, tries: int = 8):
    """`get(*args)`, waiting and trying again when a server asks for fewer requests (HTTP 429) or drops one."""
    for k in range(tries):
        try:
            return get(*args)
        except OSError as e:  # URLError, HTTPError, timeouts and short reads
            if k == tries - 1 or (isinstance(e, urllib.error.HTTPError) and e.code not in (403, 429, 500, 502, 503, 504)):
                raise
            time.sleep(15 * (k + 1))


def polite_range(url: str, start: int, stop: int) -> bytes:
    return politely(http_range, url, start, stop)


def ranged_size(url: str) -> int:
    """Size of a file on a server that answers range requests but not HEAD."""
    def get():
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return int(r.headers["Content-Range"].rsplit("/", 1)[1])
    return politely(get)


def extract_cbin(rec: manifest.Recording):
    """Segments of a SpikeGLX recording that mtscomp compressed, stored uncompressed inside a tar file at `rec.url`.

    `cbin_offset` is the byte offset of the .cbin member in the tar file, and `ch_range` the byte range of its .ch
    index. Each chunk is zlib over the time differences of the samples, stored one channel after another.
    """
    index = json.loads(polite_range(rec.url, *rec.ch_range))
    if (index["algorithm"], index["dtype"], index["do_time_diff"], index["do_spatial_diff"], index["chunk_order"]) != \
            ("zlib", "int16", True, False, "F"):
        raise ValueError(f"{rec.id}: unsupported mtscomp settings")
    c, bounds, offsets, base = index["n_channels"], index["chunk_bounds"], index["chunk_offsets"], rec.cbin_offset
    c0, c1 = rec.channel_range if rec.channel_range else (0, c)
    n = rec.segment_samples
    for pos, s in zip(rec.positions, starts(bounds[-1], rec)):
        first = int(np.searchsorted(bounds, s, side="right")) - 1
        last = int(np.searchsorted(bounds, s + n, side="left"))
        buf = polite_range(rec.url, base + offsets[first], base + offsets[last])
        parts = []
        for i in range(first, last):
            b = zlib.decompress(buf[offsets[i] - offsets[first]:offsets[i + 1] - offsets[first]])
            d = np.frombuffer(b, dtype="<i2").reshape((bounds[i + 1] - bounds[i], c), order="F")
            parts.append(np.cumsum(d, axis=0, dtype=np.int16))
        x = np.concatenate(parts)[s - bounds[first]:s - bounds[first] + n, c0:c1]
        yield pos, s, (bounds[-1], c), x, dict(channel_range=[c0, c1], cbin_offset=base, ch_range=rec.ch_range)


class RangeFile(io.RawIOBase):
    """A remote file that `zipfile` can read its directory from."""

    def __init__(self, url: str):
        self.url, self.size, self.pos = url, ranged_size(url), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = polite_range(self.url, self.pos, self.pos + n)
        self.pos += n
        return n


def extract_zip(rec: manifest.Recording):
    """Segments of an int16 binary file stored as `member` of a zip archive at `rec.url`.

    A deflated member can only be read from its start, so everything before the last segment is downloaded and
    decompressed, but not kept.
    """
    with zipfile.ZipFile(io.BufferedReader(RangeFile(rec.url), 1 << 20)) as z:
        info = z.getinfo(rec.member)
    header = polite_range(rec.url, info.header_offset, info.header_offset + 30)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    data = info.header_offset + 30 + name_len + extra_len
    c = rec.channels
    c0, c1 = rec.channel_range if rec.channel_range else (0, c)
    n_rows = info.file_size // (2 * c)
    size = 2 * c * rec.segment_samples
    begin = starts(n_rows, rec)
    common = dict(channel_range=[c0, c1], member=info.filename)
    if info.compress_type == zipfile.ZIP_STORED:
        for pos, s in zip(rec.positions, begin):
            x = np.frombuffer(polite_range(rec.url, data + 2 * c * s, data + 2 * c * s + size), dtype="<i2").reshape(-1, c)
            yield pos, s, (n_rows, c), x[:, c0:c1], common
        return
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError(f"{rec.id}: unsupported zip compression {info.compress_type}")
    inflate, done, out = zlib.decompressobj(-15), 0, 0  # decompressor, bytes read, bytes decompressed
    todo = [(pos, s, bytearray()) for pos, s in zip(rec.positions, begin)]
    while todo:
        if done >= info.compress_size:
            raise IOError(f"{rec.id}: {info.filename} ended early")
        buf = polite_range(rec.url, data + done, data + min(done + ZIP_STEP, info.compress_size))
        done += len(buf)
        block = inflate.decompress(buf)
        for pos, s, seg in todo:
            a, b = 2 * c * s - out, 2 * c * s + size - out
            seg += block[max(a, 0):max(b, 0)]
        out += len(block)
        while todo and len(todo[0][2]) == size:
            pos, s, seg = todo.pop(0)
            yield pos, s, (n_rows, c), np.frombuffer(bytes(seg), dtype="<i2").reshape(-1, c)[:, c0:c1], common


SOURCES = {"dandi": extract_dandi, "s3": extract_s3, "zarr": extract_zarr, "cbin": extract_cbin, "zip": extract_zip}


def segments(rec: manifest.Recording):
    """The position and the int16 values of each segment, from data/ if all are there, else streamed and not saved."""
    if all(p.exists() for p in rec.segment_paths()):
        for pos in rec.positions:
            yield pos, np.load(rec.segment_path(pos), allow_pickle=False)
        return
    for pos, _, _, x, _ in SOURCES[rec.source](rec):
        yield pos, np.ascontiguousarray(x, dtype=np.int16)


def extract(rec: manifest.Recording, force: bool = False):
    paths = rec.segment_paths()
    if not force and all(p.exists() for p in paths):
        print(f"{rec.id}: already extracted", flush=True)
        return
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for pos, start, full_shape, x, info in SOURCES[rec.source](rec):
        t0 = time.time()
        x = np.ascontiguousarray(x, dtype=np.int16)
        path = rec.segment_path(pos)
        np.save(path, x)
        meta = dict(recording=rec.id, position=pos, start=start, shape=list(x.shape), full_shape=list(full_shape),
                    sha256=sha256(x), source=rec.source, dandiset=rec.dandiset, asset=rec.asset, series=rec.series,
                    url=rec.url, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()})
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(f"{rec.id} p{int(pos * 100)}: {x.shape} min {x.min()} max {x.max()} ({time.time() - t0:.0f} s)",
              flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*", help="recording ids (default: all)")
    ap.add_argument("--force", action="store_true", help="download again even if the segments exist")
    a = ap.parse_args(argv)
    failed = []
    for rec in manifest.select(a.ids):
        try:
            extract(rec, a.force)
        except Exception as e:  # noqa: BLE001  (report and continue with the other recordings)
            print(f"{rec.id}: FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            failed.append(rec.id)
    if failed:
        print("failed:", " ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
