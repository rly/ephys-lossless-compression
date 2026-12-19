"""Download the benchmark segments by streaming only the needed byte ranges or chunks from DANDI or S3.

    python -m elc.extract [recording ids ...]

Each segment is saved as an int16 .npy file of shape (samples, channels), with a JSON sidecar that records
where it came from and the SHA-256 of its bytes.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request

import h5py
import numcodecs
import numpy as np
import remfile
import wavpack_numcodecs  # noqa: F401  (registers the WavPack codec with numcodecs)

from . import manifest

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
    n_rows = http_size(rec.url) // (2 * c)
    for pos, s in zip(rec.positions, starts(n_rows, rec)):
        buf = http_range(rec.url, 2 * c * s, 2 * c * (s + rec.segment_samples))
        x = np.frombuffer(buf, dtype="<i2").reshape(-1, c)
        yield pos, s, (n_rows, c), x, {}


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


def extract(rec: manifest.Recording, force: bool = False):
    paths = rec.segment_paths()
    if not force and all(p.exists() for p in paths):
        print(f"{rec.id}: already extracted", flush=True)
        return
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    gen = {"dandi": extract_dandi, "s3": extract_s3, "zarr": extract_zarr}[rec.source](rec)
    for pos, start, full_shape, x, info in gen:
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
