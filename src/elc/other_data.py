"""Read the chunks of the datasets outside electrophysiology that other_datasets.toml lists.

    python -m elc.other_data [dataset ids ...]

Saves each chunk as data/other/<dataset>/<role>-<number>.npy (in ELC_DATA, if it is set), and compares what it read,
including the SHA-256 of the values, with the rows of the dataset in results/other_chunks.csv. There is one row for each
run of chunks. A difference is an error, unless --record is given, which writes the rows. Nothing is compressed.

It needs the packages of the extra `other` (pip install -e '.[other]').

A file is divided into whole chunks of the shape given in other_datasets.toml. At each position p of [defaults], a run
of `run` chunks, in row-major order, starts at the chunk whose index is floor(p * n) on every axis of n chunks, or
earlier if the run would pass the end of the array. A chunk in which more than `max_fill` of the values are the
dataset's fill value is passed over, and the run goes on with the next one. A file that is a single chunk is used
whole, or left out if it has too many fill values. `extent` gives the length of each axis that is used, from its start.
A file can have a `fill` of its own. A chunk whose median is below the `min_median` of its file is passed over too.
"""
import argparse
import csv
import functools
import gzip
import hashlib
import io
import json
import struct
import sys
import tomllib
import urllib.error
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor

import h5py
import numcodecs
import numpy as np
import remfile

from . import extract, manifest

MANIFEST = manifest.REPO / "other_datasets.toml"
RECORD = manifest.REPO / "results" / "other_chunks.csv"
COLUMNS = ["dataset", "role", "file", "position", "first_chunk", "last_chunk", "chunks", "passed_over", "chunk_shape",
           "dtype", "bytes", "min", "max", "fill_fraction", "most_common", "sha256"]


class Remote:
    """An array of which `read` returns the part given by a tuple of slices."""

    def __init__(self, shape, read):
        self.shape, self.read = tuple(shape), read


def in_memory(a):
    return Remote(a.shape, lambda s: a[s])


def open_zarr(file):
    """A zarr v2 array without filters. Leading axes of length 1 are dropped."""
    url = file["url"]
    meta = json.loads(extract.http_get(url + "/.zarray"))
    if meta["zarr_format"] != 2 or meta["order"] != "C" or meta.get("filters"):
        raise ValueError(f"unsupported zarr array: {meta}")
    extra = len(meta["shape"]) - file.get("ndim", len(meta["shape"]))
    if any(n != 1 for n in meta["shape"][:extra]):
        raise ValueError(f"leading axes longer than 1: {meta['shape']}")
    chunks, separator = meta["chunks"], meta.get("dimension_separator", ".")
    codec = numcodecs.get_codec(meta["compressor"])

    def read(slices):
        slices = (slice(0, 1),) * extra + slices
        if any(s.start % c or s.stop - s.start != c for s, c in zip(slices, chunks)):
            raise ValueError("only whole stored chunks can be read")
        key = separator.join(str(s.start // c) for s, c in zip(slices, chunks))
        try:
            data = codec.decode(extract.politely(extract.http_get, f"{url}/{key}", tries=3))
        except urllib.error.HTTPError as e:
            if e.code not in (403, 404):
                raise
            return np.full(chunks[extra:], meta["fill_value"], dtype=meta["dtype"])  # a chunk that was not stored
        return np.frombuffer(data, dtype=meta["dtype"]).reshape(chunks[extra:])
    return Remote(meta["shape"][extra:], read)


def open_dandi(file):
    f = h5py.File(remfile.File(extract.DANDI_DOWNLOAD.format(asset=file["asset"])), "r")
    d = f[file["series"]]["data"]
    return Remote(d.shape, lambda s: d[s])


def open_hdf5(file):
    """An HDF5 file that is downloaded whole."""
    f = h5py.File(io.BytesIO(extract.http_get(file["url"])), "r")
    d = f[file["series"]]
    return Remote(d.shape, lambda s: d[s])


def open_raw(file):
    """An array in row-major order from byte `offset` of an uncompressed file, read by its first axes."""
    dtype, shape, offset = np.dtype(file["stored_dtype"]), file["shape"], file.get("offset", 0)

    @functools.lru_cache(maxsize=1)  # chunks side by side lie in the same rows
    def rows_at(start, stop):
        return extract.polite_range(file["url"], start, stop)

    def read(slices):
        # the longest leading part of the axes that are read one index at a time, then one range of bytes
        lead = [range(s.start, s.stop) for s in slices[:-2]]
        rows, out = slices[-2], []
        for index in np.ndindex(*[len(r) for r in lead]):
            first = 0
            for r, i, n in zip(lead, index, shape):
                first = first * n + r[i]
            start = offset + (first * shape[-2] + rows.start) * shape[-1] * dtype.itemsize
            size = (rows.stop - rows.start) * shape[-1] * dtype.itemsize
            out.append((start, start + size))
        with ThreadPoolExecutor(8) as pool:
            parts = pool.map(lambda r: rows_at(*r), out)
            a = np.stack([np.frombuffer(b, dtype).reshape(-1, shape[-1])[:, slices[-1]] for b in parts])
        return a.reshape([s.stop - s.start for s in slices])
    return Remote(shape, read)


def open_tiff(file):
    import tifffile
    return in_memory(tifffile.imread(io.BytesIO(extract.http_get(file["url"]))))


def open_fits(file):
    """The SCI extension of an uncompressed FITS file of unsigned 16-bit values."""
    data, at, header = extract.http_get(file["url"]), 0, {}
    while header.get("EXTNAME") != "'SCI":
        cards, end = {}, at
        while True:
            card = data[end:end + 80].decode("latin1")
            end += 80
            if card.startswith("END "):
                break
            if card[8:10] == "= ":
                cards[card[:8].strip()] = card[10:].split("/")[0].split()[0] if card[10:].strip() else ""
        header, at = cards, -(-end // 2880) * 2880
        shape = [int(header[f"NAXIS{i}"]) for i in range(int(header["NAXIS"]), 0, -1)]
        start, at = at, at + -(-(abs(int(header["BITPIX"])) // 8 * int(np.prod(shape)) if shape else 0) // 2880) * 2880
    if header["BITPIX"] != "16" or float(header["BZERO"]) != 32768:
        raise ValueError(f"unsupported FITS image: {header}")
    a = np.frombuffer(data, ">u2", int(np.prod(shape)), start).reshape(shape) ^ 0x8000  # adds 32768 modulo 2^16
    return in_memory(a.reshape([n for n in shape[:-3] if n != 1] + shape[-3:]))


def open_nifti(file):
    """A gzipped NIfTI-1 file, as (volumes, slices, rows, columns)."""
    data = gzip.decompress(extract.http_get(file["url"]))
    n = struct.unpack("<8h", data[40:56])
    if struct.unpack("<h", data[70:72])[0] != 4:
        raise ValueError("the values are not int16")
    offset = int(struct.unpack("<f", data[108:112])[0])
    shape = n[n[0]:0:-1]
    return in_memory(np.frombuffer(data, "<i2", int(np.prod(shape)), offset).reshape(shape))


def open_edf(file):
    """The signals of an EDF file that have the sampling rate of the first one, as (samples, channels), without the
    annotations."""
    data = extract.politely(extract.http_get, file["url"])
    header, records, n = int(data[184:192]), int(data[236:244]), int(data[252:256])
    labels = [data[256 + 16 * i:272 + 16 * i].decode().strip() for i in range(n)]
    counts = [int(data[256 + 216 * n + 8 * i:264 + 216 * n + 8 * i]) for i in range(n)]
    a = np.frombuffer(data, "<i2", records * sum(counts), header).reshape(records, -1)
    starts = np.cumsum([0] + counts)
    keep = [i for i in range(n) if labels[i] != "EDF Annotations" and counts[i] == counts[0]]
    return in_memory(np.stack([a[:, starts[i]:starts[i + 1]].reshape(-1) for i in keep], axis=1))


def open_wav_zip(file):
    """A zip archive with one WAV file for each channel, as (samples, channels)."""
    channels = []
    with zipfile.ZipFile(io.BytesIO(extract.http_get(file["url"]))) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".wav")):
            with wave.open(io.BytesIO(z.read(name))) as w:
                if w.getsampwidth() != 2 or w.getnchannels() != 1:
                    raise ValueError(f"{name} is not 16-bit mono")
                channels.append(np.frombuffer(w.readframes(w.getnframes()), "<i2"))
    return in_memory(np.stack(channels, axis=1))


OPEN = {"zarr": open_zarr, "dandi": open_dandi, "hdf5": open_hdf5, "raw": open_raw, "tiff": open_tiff,
        "fits": open_fits, "nifti": open_nifti, "edf": open_edf, "wav-zip": open_wav_zip}


def load():
    """The defaults and the datasets, with each file's own entries over those of its dataset."""
    with open(MANIFEST, "rb") as f:
        m = tomllib.load(f)
    return m["defaults"], m["dataset"]


def files(dataset):
    """(role, file) for every file. An entry with `urls` stands for one file for each url."""
    for entry in dataset["file"]:
        shared = {k: v for k, v in entry.items() if k not in ("role", "urls")}
        for url in entry.get("urls", [None]):
            yield entry["role"], {**dataset.get("read", {}), **shared, **({"url": url} if url else {})}


def run_starts(grid, positions, run):
    total = int(np.prod(grid))
    return [max(0, min(int(np.ravel_multi_index([int(p * n) for n in grid], grid)), total - run)) for p in positions]


def most_common_share(values):
    return float(np.unique(values, return_counts=True)[1].max() / values.size)


def check_record(dataset_id, old, new):
    """Raise an error if the rows just read differ from the recorded ones."""
    new = [{k: str(v) for k, v in row.items()} for row in new]
    for before, after in zip(old, new):
        if changed := [k for k in COLUMNS if before[k] != after[k]]:
            raise ValueError(f"{dataset_id}: {after['role']} {after['file']} at {after['position'] or 'start'} differs "
                             f"from {RECORD.name} in {', '.join(changed)}")
    if len(old) != len(new):
        raise ValueError(f"{dataset_id}: {len(new)} runs of chunks were read, and {RECORD.name} has {len(old)}")


def runs(array, chunk, positions, run, fill, max_fill, rows=None, extent=None, min_median=None):
    """(position, [(chunk index, values)], chunks passed over) for each position. `rows` limits the first axis, and
    `extent` the length of every axis. A chunk of None is the whole array."""
    shape = extent or array.shape
    first, last = rows or (0, shape[0])
    if chunk is None:
        chunk, positions, run = array.shape, [0.0], 1
    grid = [(last - first) // chunk[0]] + [n // c for n, c in zip(shape[1:], chunk[1:])]
    total, used = int(np.prod(grid)), set()
    if total < 1:
        raise ValueError(f"no whole chunk of {chunk} in {array.shape}")
    for position, at in zip(positions, run_starts(grid, positions, run)):
        taken, passed = [], 0
        while len(taken) < run and at < total:
            index = tuple(int(i) for i in np.unravel_index(at, grid))
            at += 1
            if index in used:
                continue
            origin = (first + index[0] * chunk[0],) + tuple(i * c for i, c in zip(index[1:], chunk[1:]))
            values = np.ascontiguousarray(array.read(tuple(slice(o, o + c) for o, c in zip(origin, chunk))))
            mostly_fill = fill is not None and np.count_nonzero(values == fill) > max_fill * values.size
            if mostly_fill or (min_median is not None and np.median(values) < min_median):
                passed += 1
                continue
            used.add(index)
            taken.append((index, values.astype(values.dtype.newbyteorder("<"), copy=False)))
        yield position, taken, passed


def extract_dataset(dataset, defaults):
    out_dir = manifest.data_dir() / "other" / dataset["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.npy"):
        old.unlink()
    rows, number = [], {"tune": 0, "test": 0}
    chunk = dataset.get("chunk")
    for role, file in files(dataset):
        array = OPEN[file["source"]](file)
        name, fill = file.get("path") or file["url"], file.get("fill", dataset.get("fill"))
        for position, taken, passed in runs(array, chunk, defaults["positions"], dataset.get("run", 1), fill,
                                            defaults["max_fill"], file.get("rows"), dataset.get("extent"),
                                            file.get("min_median")):
            if chunk is not None and len(taken) < dataset.get("run", 1):
                raise ValueError(f"{dataset['id']}: {name} has too few chunks at {position}")
            if not taken:
                print(f"{dataset['id']} {role}: left out {name}, mostly fill values", flush=True)
                continue
            digest = hashlib.sha256()
            for _, values in taken:
                if values.dtype != np.dtype(dataset["dtype"]):
                    raise ValueError(f"{dataset['id']}: expected {dataset['dtype']}, found {values.dtype}")
                digest.update(values.tobytes())
                squeezed = values.reshape([n for n in values.shape if n != 1])
                np.save(out_dir / f"{role}-{number[role]:04d}.npy", squeezed)
                number[role] += 1
            filled = sum(np.count_nonzero(v == fill) for _, v in taken) if fill is not None else 0
            size = sum(v.size for _, v in taken)
            rows.append(dict(
                dataset=dataset["id"], role=role, file=name, position=position if chunk else "", passed_over=passed,
                first_chunk=" ".join(map(str, taken[0][0])), last_chunk=" ".join(map(str, taken[-1][0])),
                chunks=len(taken), chunk_shape=" ".join(map(str, squeezed.shape)), dtype=dataset["dtype"],
                bytes=sum(v.nbytes for _, v in taken), min=min(int(v.min()) for _, v in taken),
                max=max(int(v.max()) for _, v in taken), fill_fraction=round(filled / size, 4),
                most_common=round(max(most_common_share(v) for _, v in taken), 4),
                sha256=digest.hexdigest()))
    for role in ("tune", "test"):
        mine = [r for r in rows if r["role"] == role]
        if mine:
            print(f"{dataset['id']} {role}: {sum(r['chunks'] for r in mine)} chunks, "
                  f"{sum(r['bytes'] for r in mine) / 1e6:.0f} MB", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="dataset ids (default: all)")
    parser.add_argument("--record", action="store_true", help="write the rows, without comparing them")
    args = parser.parse_args(argv)
    defaults, datasets = load()
    known = [d["id"] for d in datasets]
    if unknown := set(args.ids) - set(known):
        raise SystemExit(f"unknown dataset ids: {sorted(unknown)}")
    failed = []
    for dataset in datasets:
        if args.ids and dataset["id"] not in args.ids:
            continue
        recorded = []
        if RECORD.exists():
            with open(RECORD, newline="") as f:
                recorded = list(csv.DictReader(f))
        try:
            new = extract_dataset(dataset, defaults)
            if not args.record:
                check_record(dataset["id"], [r for r in recorded if r["dataset"] == dataset["id"]], new)
        except Exception as e:  # noqa: BLE001  (report and continue with the other datasets)
            print(f"{dataset['id']}: FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            failed.append(dataset["id"])
            continue
        if not args.record:
            continue
        table = sorted([r for r in recorded if r["dataset"] != dataset["id"]] + new, key=lambda r: known.index(r["dataset"]))
        with open(RECORD, "w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
