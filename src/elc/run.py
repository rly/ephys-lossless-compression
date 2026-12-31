"""Run the codecs on the extracted segments and record sizes and single-threaded timings.

    python -m elc.run [--recordings ID ...] [--codecs NAME ...] [--force]

Each segment is cut into one-second chunks (whole chunks only). Every chunk is encoded and decoded, the decoded chunk
is compared with the original, and the time of the faster of two runs is kept for each direction (one run when the
first takes longer than half a second). Results go to results/raw/<recording>.json, one row per segment and codec;
rows for codecs that are not rerun are kept. Each row records the time at which it was measured (timestamp, in seconds
since the epoch, with timestamp_source "run"). Rows measured before run.py recorded times carry the time of the git
commit that first stored their values, with timestamp_source "git commit"; the measurement came before that commit.
Rows of the deltazig C library also record the commit that the library was built from and the version of libzstd
(library), because the environment of a file is that of its latest run, and the library can differ between runs.
With no --codecs, codecs that the installed libraries cannot run (of the deltazig configurations, those that the
build named by DELTAZIG_LIBRARY does not support) are skipped.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

from . import codecs as codec_mod
from . import deltazig_c, manifest

RAW = manifest.REPO / "results" / "raw"
PACKAGES = ["numpy", "h5py", "hdf5plugin", "blosc2-deltazig", "numcodecs", "pcodec", "wavpack-numcodecs", "mtscomp",
            "muxpred"]


def timed(f, *args):
    t0 = time.perf_counter()
    out = f(*args)
    t = time.perf_counter() - t0
    if t < 0.5:
        t0 = time.perf_counter()
        out = f(*args)
        t = min(t, time.perf_counter() - t0)
    return out, t


def run_chunked(codec, x, rows):
    n = x.shape[0] // rows
    nbytes = enc_s = dec_s = 0
    for i in range(n):
        c = np.ascontiguousarray(x[i * rows:(i + 1) * rows])
        b, te = timed(codec.encode, c)
        y, td = timed(codec.decode, b, c.shape, c.dtype)
        if not np.array_equal(y, c):
            raise AssertionError(f"{codec.name}: chunk {i} differs after decoding")
        nbytes += len(b)
        enc_s += te
        dec_s += td
    return n, nbytes, enc_s, dec_s


def run_segment(codec, x, rows, rate):
    n = x.shape[0] // rows
    xs = np.ascontiguousarray(x[:n * rows])
    nbytes, enc_s, dec_s, y = codec.run_segment(xs, rate)
    if not np.array_equal(y, xs):
        raise AssertionError(f"{codec.name}: segment differs after decoding")
    return n, nbytes, enc_s, dec_s


def environment():
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    cpu = platform.processor()
    if sys.platform == "darwin":

        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    try:
        versions["deltazig (C library)"] = deltazig_c.versions()
    except (FileNotFoundError, RuntimeError):  # no library, or one older than its sources, with no deltazig selected
        versions["deltazig (C library)"] = None
    return dict(python=platform.python_version(), platform=platform.platform(), cpu=cpu, packages=versions)


def run_recording(rec, codecs, force):
    out = RAW / f"{rec.id}.json"
    rows_out = json.loads(out.read_text())["rows"] if out.exists() else []
    names = {c.name for c in codecs}
    if not force:
        done = {(r["position"], r["codec"]) for r in rows_out}
    else:
        rows_out = [r for r in rows_out if r["codec"] not in names]
        done = set()
    rows = rec.chunk_samples
    for path, pos in zip(rec.segment_paths(), rec.positions):
        if not path.exists():
            print(f"{rec.id}: missing {path.name}; run python -m elc.extract {rec.id}", file=sys.stderr)
            continue
        x = np.load(path)
        for codec in codecs:
            if (pos, codec.name) in done or not codec.applies(rec, (rows, x.shape[1])):
                continue
            if codec.run_segment is not None:
                n, nbytes, enc_s, dec_s = run_segment(codec, x, rows, rec.rate)
            else:
                n, nbytes, enc_s, dec_s = run_chunked(codec, x, rows)
            raw = n * rows * x.shape[1] * x.dtype.itemsize
            rows_out = [r for r in rows_out if not (r["position"] == pos and r["codec"] == codec.name)]
            row = dict(recording=rec.id, position=pos, codec=codec.name, chunks=n, chunk_shape=[rows, x.shape[1]],
                       raw_bytes=raw, compressed_bytes=nbytes, encode_s=enc_s, decode_s=dec_s, timestamp=time.time(),
                       timestamp_source="run")
            if codec.family == "deltazig":
                row["library"] = deltazig_c.versions()
            rows_out.append(row)
            print(f"{rec.id} p{int(pos * 100)} {codec.name:30s} ratio {raw / nbytes:6.3f}  "
                  f"enc {raw / enc_s / 1e6:7.1f} MB/s  dec {raw / dec_s / 1e6:7.1f} MB/s", flush=True)
            RAW.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(dict(environment=environment(), rows=rows_out), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*")
    ap.add_argument("--codecs", nargs="*")
    ap.add_argument("--force", action="store_true", help="rerun the selected codecs even if results exist")
    a = ap.parse_args(argv)
    codecs = codec_mod.select(a.codecs)
    skipped = sorted({c.name for c in codec_mod.all_codecs()} - {c.name for c in codecs}) if not a.codecs else []
    if skipped:
        print(f"skipping codecs that the installed libraries cannot run: {', '.join(skipped)}", file=sys.stderr)
    if any(c.family == "deltazig" for c in codecs):
        deltazig_c.versions()  # refuses a library that is older than its sources, before anything is measured
    for rec in manifest.select(a.recordings):
        run_recording(rec, codecs, a.force)


if __name__ == "__main__":
    main()
