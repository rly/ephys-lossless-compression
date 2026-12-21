"""Measure how well the deltazig format would compress rescaled Neuropixels recordings if each chunk were first mapped
back to the converter's codes.

Open Ephys stores each Neuropixels value as round(code x s - o), in units of 0.195 µV, where the step s is set by the
probe and gain and the offset o is set once for each channel (notebooks/rescaled_codes.ipynb, section 5). Where the
probe's gain calibration was applied, s is multiplied by a correction of each channel, close to 1. Because s is larger
than 1, the codes can be recovered from the stored values. The values of allen-vc-715093703-lf were truncated toward
zero instead of rounded (notebooks/not_as_acquired.ipynb, section 4.1), so on its channels whose values cross zero,
the values on one side of zero are corrected.

For each channel of a recording, the step is fitted once, on the first chunk, as the step within 3% of the probe's
nominal step that puts the most values on a grid. For each one-second chunk of the benchmark, and each channel, the
grid's phase phi (the negative of o) is then fitted on the chunk, as the middle of the interval of phases that put the
most of the channel's values on the grid. The step and the phase are held in fixed point, as S = round(s x 2^20) and
F = round(phi x 2^20). Each value v is mapped to the code c = round((v - phi) / s), the value is recomputed in integer
arithmetic as v' = floor((S x c + F + 2^19) / 2^20), and the correction e = v - v' is kept, which is 0 for a value on
the grid. The codes and, where any correction is not 0, the corrections are encoded with the deltazig format's C
library as in the benchmark's deltazig-v0.1 configuration (tiles of up to 2000 samples of all channels, the trial of
both modes, zstd level 1), and the chunk's parameters are counted as 1 + 8 x channels bytes. Every chunk is decoded and
compared with the original. The ratio of the best of the two encodings of each chunk (as stored, or as codes and
corrections, with one more byte for the choice) is also given, as an encoder that tries both would reach.

Usage: python scripts/grid_codes.py [--recordings ID ...] [--out results/grid_codes.csv]

Writes one row per recording, with the stored ratios of deltazig-v0.1 and pcodec-12-cm from results/raw for comparison.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from elc import deltazig_c, manifest

ROOT = Path(__file__).resolve().parents[1]
UNIT = 0.195  # µV, the unit of the values that Open Ephys writes for Neuropixels electrode channels
NP1_AP = 1.2e6 / 1024 / 500 / UNIT  # about 12.02
NP1_LF = 1.2e6 / 1024 / 250 / UNIT  # about 24.04
NP2_14 = 1e6 / 2**14 / 80 / UNIT  # about 3.91
NOMINAL = {
    "aind-625749-np1-ap": NP1_AP, "aind-634568-np1-ap": NP1_AP, "aind-634569-np1-ap": NP1_AP,
    "aind-634571-np1-ap": NP1_AP, "allen-vbn-1044385384-ap": NP1_AP, "allen-dg-1187475832-ap": NP1_AP,
    "allen-vc-715093703-lf": NP1_LF, "allen-vc-715093703-ap": NP1_AP,
    "aind-595262-np2": NP2_14, "aind-602454-np2": NP2_14, "aind-612962b-np2": NP2_14, "aind-612962c-np2": NP2_14,
    "aind-618197-np2": NP2_14, "aind-618318-np2": NP2_14, "aind-618384-np2": NP2_14, "aind-621362-np2": NP2_14,
}
OFF_GRID = {"allen-vc-715093703-ap"}  # re-referenced before storage, so its values are not on a grid
FRACTION_BITS = 20
ONE = 1 << FRACTION_BITS
FIELDS = ["group", "recording", "nominal_step", "median_step", "chunks", "raw_bytes", "deltazig_bytes", "codes_bytes",
          "corrections_bytes", "parameter_bytes", "best_bytes", "chunks_as_codes", "nonzero_corrections",
          "channels_off_grid", "phase_spread", "ratio_deltazig", "ratio_codes", "ratio_best", "ratio_deltazig_stored",
          "ratio_pcodec_12_stored", "deltazig_commit", "libzstd"]


def on_grid(u, n, steps):
    """For each candidate step, the number of values on the grid whose phase is the circular mean of the values'."""
    angle = 2 * np.pi * u[None, :] / steps[:, None]
    phi = steps * np.angle((n * np.exp(1j * angle)).sum(axis=1)) / (2 * np.pi)
    d = u[None, :] - phi[:, None]
    d -= steps[:, None] * np.rint(d / steps[:, None])
    return ((d >= -0.5) & (d < 0.5)) @ n


def fit_step(v, nominal):
    """The step, in units of 2^-20, within 3% of the nominal step, that puts the most values of one channel on a grid.

    A coarse search scores each step with the circular mean of the values' phases, and a search within 0.03% of its
    result scores each step with the phase that puts the most values on the grid (fit_phase)."""
    u, n = np.unique(v, return_counts=True)
    u = u.astype(np.float64)
    coarse = nominal * np.linspace(0.97, 1.03, 1201)
    best = coarse[np.argmax(on_grid(u, n, coarse))]
    fine = best * np.linspace(1 - 3e-4, 1 + 3e-4, 601)
    scores = np.array([phase_on_grid(u, n, s)[1] for s in fine])
    top = fine[scores == scores.max()]
    return int(round(top[len(top) // 2] * ONE))


def phase_on_grid(u, n, step):
    """The phase of the grid of the given step that holds the most of the distinct values u (counted n times each),
    and the number of values that it holds."""
    phi0 = step * np.angle(np.mean(np.exp(2j * np.pi * u / step))) / (2 * np.pi)
    d = u - step * np.rint((u - phi0) / step)
    order = np.argsort(d)
    d, n = d[order], n[order]
    cum = np.concatenate([[0], np.cumsum(n)])
    # Windows [d[i], d[i] + 1): the values whose d lies in a window are on the grid of any phase in (d[j] - 1/2,
    # d[i] + 1/2], where j is the window's last index.
    end = np.searchsorted(d, d + 1, side="left")
    counts = cum[end] - cum[np.arange(len(d))]
    i = int(np.argmax(counts))
    j = int(end[i]) - 1
    return (d[i] + d[j]) / 2, int(counts[i])


def fit_phase(v, step):
    """The phase, in units of 2^-20, of the grid of the given step that holds the most values of one channel, and
    whether it holds all of them."""
    u, n = np.unique(v, return_counts=True)
    phase, held = phase_on_grid(u.astype(np.float64), n, step)
    return int(round(phase * ONE)), held == len(v)


def recompute(c, steps, phases):
    """floor((S x c + F + 2^19) / 2^20), in integer arithmetic."""
    return (steps[None, :] * c + phases[None, :] + ONE // 2) >> FRACTION_BITS


def to_codes(x, steps, phases):
    c = np.rint((x - phases[None, :] / ONE) / (steps[None, :] / ONE)).astype(np.int64)
    return c, x.astype(np.int64) - recompute(c, steps, phases)


def stored_ratio(rid, codec):
    path = ROOT / "results" / "raw" / f"{rid}.json"
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text())["rows"] if r["codec"] == codec]
    if not rows:
        return None
    return sum(r["raw_bytes"] for r in rows) / sum(r["compressed_bytes"] for r in rows)


def measure(rec, library):
    nominal = NOMINAL[rec.id]
    rows = rec.chunk_samples
    segments = [np.load(p) for p in rec.segment_paths()]
    first = segments[0][:rows]
    steps = np.array([fit_step(first[:, j], nominal) for j in range(first.shape[1])], dtype=np.int64)
    t = dict(chunks=0, raw_bytes=0, deltazig_bytes=0, codes_bytes=0, corrections_bytes=0, parameter_bytes=0,
             best_bytes=0, chunks_as_codes=0, nonzero=0, values=0, off_grid=0, channel_chunks=0)
    all_phases = []
    for s, segment in enumerate(segments):
        for k in range(segment.shape[0] // rows):
            x = np.ascontiguousarray(segment[k * rows:(k + 1) * rows])
            fits = [fit_phase(x[:, j], steps[j] / ONE) for j in range(x.shape[1])]
            phases = np.array([f[0] for f in fits], dtype=np.int64)
            all_phases.append(phases)
            c, e = to_codes(x, steps, phases)
            if c.min() < -2**15 or c.max() >= 2**15 or e.min() < -2**15 or e.max() >= 2**15:
                raise ValueError(f"{rec.id}: codes or corrections outside int16")
            plain = deltazig_c.encode(x)
            codes = deltazig_c.encode(c.astype(np.int16))
            corrections = deltazig_c.encode(e.astype(np.int16)) if e.any() else b""
            c_back = deltazig_c.decode(codes, x.shape, np.int16).astype(np.int64)
            e_back = deltazig_c.decode(corrections, x.shape, np.int16).astype(np.int64) if corrections else 0
            if not np.array_equal(recompute(c_back, steps, phases) + e_back, x):
                raise AssertionError(f"{rec.id}: chunk {k} of segment {s} differs after decoding")
            if not np.array_equal(deltazig_c.decode(plain, x.shape, x.dtype), x):
                raise AssertionError(f"{rec.id}: chunk {k} of segment {s} differs after decoding as stored")
            parameters = 1 + 8 * x.shape[1]
            as_codes = len(codes) + len(corrections) + parameters
            t["chunks"] += 1
            t["raw_bytes"] += x.nbytes
            t["deltazig_bytes"] += len(plain)
            t["codes_bytes"] += len(codes)
            t["corrections_bytes"] += len(corrections)
            t["parameter_bytes"] += parameters
            t["best_bytes"] += min(len(plain), as_codes) + 1
            t["chunks_as_codes"] += as_codes < len(plain)
            t["nonzero"] += int(np.count_nonzero(e))
            t["values"] += e.size
            t["off_grid"] += sum(not f[1] for f in fits)
            t["channel_chunks"] += len(fits)
    p = np.array(all_phases) / ONE
    period = steps / ONE
    # The spread of each channel's phase over the chunks, taken around its first chunk's phase, modulo the step.
    wrapped = (p - p[:1] + period / 2) % period - period / 2
    spread = float(np.max(wrapped.max(axis=0) - wrapped.min(axis=0)))
    raw = t["raw_bytes"]
    row = dict(group=rec.group, recording=rec.id, nominal_step=round(nominal, 4),
               median_step=round(float(np.median(steps)) / ONE, 4), chunks=t["chunks"], raw_bytes=raw,
               deltazig_bytes=t["deltazig_bytes"], codes_bytes=t["codes_bytes"],
               corrections_bytes=t["corrections_bytes"], parameter_bytes=t["parameter_bytes"],
               best_bytes=t["best_bytes"], chunks_as_codes=t["chunks_as_codes"],
               nonzero_corrections=t["nonzero"] / t["values"], channels_off_grid=t["off_grid"] / t["channel_chunks"],
               phase_spread=spread, ratio_deltazig=raw / t["deltazig_bytes"],
               ratio_codes=raw / (t["codes_bytes"] + t["corrections_bytes"] + t["parameter_bytes"]),
               ratio_best=raw / t["best_bytes"], ratio_deltazig_stored=stored_ratio(rec.id, "deltazig-v0.1"),
               ratio_pcodec_12_stored=stored_ratio(rec.id, "pcodec-12-cm"), **library)
    fmt = lambda v: "     -" if v is None else f"{v:6.3f}"  # noqa: E731
    print(f"{rec.id:26s} step {row['median_step']:8.4f}  deltazig {row['ratio_deltazig']:6.3f} "
          f"(stored {fmt(row['ratio_deltazig_stored'])})  codes {row['ratio_codes']:6.3f}  best {row['ratio_best']:6.3f}"
          f"  pcodec-12 {fmt(row['ratio_pcodec_12_stored'])}  corrections {100 * row['nonzero_corrections']:.3f}%"
          f"  off grid {100 * row['channels_off_grid']:.1f}%  phase spread {spread:.3f}", flush=True)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recordings", nargs="*", default=None, help="recording IDs (default: all in NOMINAL)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "grid_codes.csv")
    args = ap.parse_args(argv)
    library = deltazig_c.versions()
    ids = args.recordings or list(NOMINAL)
    recs = [r for r in manifest.load() if r.id in ids]
    rows = [measure(rec, library) for rec in recs]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")
    grid = [r for r in rows if r["recording"] not in OFF_GRID]
    for key in ("ratio_deltazig", "ratio_codes", "ratio_best", "ratio_pcodec_12_stored"):
        values = [r[key] for r in grid if r[key] is not None]
        if values:
            print(f"harmonic mean of {key} over {len(values)} recordings on a grid: "
                  f"{statistics.harmonic_mean(values):.3f}")


if __name__ == "__main__":
    main()
