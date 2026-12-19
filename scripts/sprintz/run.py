"""Measure Sprintz's compression ratios on the benchmark's chunks, with the x86_64 spz_cli from build.sh.

Each one-second chunk is offset to uint16 (int16 + 32768) and compressed in independent blocks in two ways: blocks
of whole rows of at most 127 KiB, the largest input of Huff0, as in the Sprintz paper's benchmark (lzbench -b127),
and the whole chunk as one block, with Huff0 applied to consecutive pieces of 127 KiB of Sprintz's output. Only
sizes are recorded, because the binary runs under emulation on Apple silicon.

Usage: python scripts/sprintz/run.py <spz_cli> [--recordings ID ...] [--out results/sprintz.csv]
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from elc import manifest

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["group", "recording", "position", "blocks", "block_rows", "chunks", "channels", "raw_bytes", "delta",
          "delta_huf", "xff", "xff_huf"]


def sizes(cli, chunk, block_rows, path):
    chunk.tofile(path)
    cmd = [str(cli), str(path), str(chunk.shape[0]), str(chunk.shape[1]), str(block_rows)]
    if sys.platform == "darwin":
        cmd = ["arch", "-x86_64"] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"spz_cli exited with {r.returncode}: {r.stderr.strip()}")
    v = r.stdout.split()
    return {k: int(b) for k, b in zip(v[0::2], v[1::2])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cli", type=Path)
    ap.add_argument("--recordings", nargs="*")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sprintz.csv")
    a = ap.parse_args()
    out = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "chunk.bin"
        for rec in manifest.select(a.recordings):
            rows = rec.chunk_samples
            for path, pos in zip(rec.segment_paths(), rec.positions):
                x = np.load(path)
                if x.dtype != np.int16:
                    raise ValueError(f"{rec.id}: dtype {x.dtype}")
                u = (x.astype(np.int32) + 32768).astype(np.uint16)
                ch, n = u.shape[1], u.shape[0] // rows
                for blocks, block_rows in [("127 KiB", max(1, 127 * 1024 // (2 * ch))), ("chunk", rows)]:
                    tot = dict(delta=0, delta_huf=0, xff=0, xff_huf=0)
                    for i in range(n):
                        for k, b in sizes(a.cli, np.ascontiguousarray(u[i * rows:(i + 1) * rows]), block_rows,
                                          tmp).items():
                            tot[k] += b
                    raw = n * rows * ch * 2
                    out.append(dict(group=rec.group, recording=rec.id, position=pos, blocks=blocks,
                                    block_rows=block_rows, chunks=n, channels=ch, raw_bytes=raw, **tot))
                    print(rec.id, pos, blocks, {k: round(raw / v, 3) for k, v in tot.items()}, flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out.relative_to(ROOT)} ({len(out)} rows)")


if __name__ == "__main__":
    main()
