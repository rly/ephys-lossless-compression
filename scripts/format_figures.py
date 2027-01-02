"""Render the figures of value maps and prediction for the README of the deltazig format.

    python scripts/format_figures.py [--deltazig ../deltazig] [--out DIR]      # deltazig-maps.png, deltazig-predict.png

Each figure is written in a light and a dark color scheme (the files ending in -dark), at twice the pixel density, to
docs/ of the deltazig clone unless --out is given. The values that the figures show are written to
results/format_figures.json, or to --json.

The chunks are the first second (30,000 samples by 384 channels) of the segments at 50% of two recordings of
datasets.toml, which `python -m elc.extract` downloads. The C library of the deltazig clone encodes them, and each chunk
is decoded and compared with its values. The reference decoder of the clone reads the value map and the predictor
from the encoded chunk, and computes the codes and the residuals that are shown. Build the library first with
`make -C ../deltazig/c`, or set DELTAZIG_LIBRARY. It needs numpy, zstandard and xxhash, and Chrome (set CHROME to the
executable if it is not in the default macOS location).

The clone is at commit 24a4517 of pull request 13 of the deltazig repository. Since commit 2164d3b, the library uses ranks
only if they save 10%, which is more than they save on the recording of the first figure, and the script then stops.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elc import manifest  # noqa: E402

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIDTH = 800
LEFT, RIGHT = 168, 764  # the plots, in CSS pixels, with the row labels to their left

RANKS_RECORDING = "ibl-cshl047-ap"
RANKS_CHANNEL = 106
RANKS_SHOWN = (0.1, 99.9)  # percentiles of the channel's values between which its values are shown
STEP_RECORDING = "aind-625749-np1-ap"
STEP_CHANNEL = 100
STEP_CODES = 7          # codes -7 to 7 are shown
TILE_ROWS = 2000        # the tile length that the library chooses for these chunks
PREDICT_TILE = 6        # rows 12,000 to 13,999
STRIP = 48              # samples in the bar rows of the prediction figure
CHANNEL_REACH = 6       # channels shown on each side of the predicted one

COLORS = {
    "": dict(bg="#ffffff", ink="#191919", gray="#666666", faint="#a8a8a8", line="#c9c9c9", cell="#f1f1f0", blue="37,125,224",
             orange="#f47230"),
    "-dark": dict(bg="#191919", ink="#efefef", gray="#9c9c9c", faint="#6f6f6f", line="#4a4a4a", cell="#262626",
                  blue="51,140,237", orange="#e76624"),
}


class Options(ctypes.Structure):
    """dz_encode_options."""
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("checksum", ctypes.c_int), ("split", ctypes.c_int), ("delta_axis", ctypes.c_uint8),
                ("haar_axes", ctypes.c_uint32), ("value_map", ctypes.c_int), ("predictor", ctypes.c_int),
                ("slot_period", ctypes.c_uint16), ("slot_width", ctypes.c_uint16), ("slot_first", ctypes.c_uint16)]


class Library:
    def __init__(self, path):
        lib = self.lib = ctypes.CDLL(str(path))
        lib.dz_default_options.restype = Options
        lib.dz_context_create.restype = ctypes.c_void_p
        lib.dz_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_void_p,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_void_p]
        self.context = lib.dz_context_create()

    def encode(self, x, **choices):
        """The chunk of the int16 array x, with the default options except for `choices`."""
        options = self.lib.dz_default_options()
        for name, value in choices.items():
            setattr(options, name, value)
        shape = (ctypes.c_uint64 * 2)(*x.shape)
        out = ctypes.create_string_buffer(x.nbytes + 2**20)
        size = ctypes.c_size_t()
        status = self.lib.dz_encode(self.context, x.ctypes.data, 0x11, 2, shape, ctypes.byref(options), out, len(out),
                                    ctypes.byref(size))
        if status:
            raise ValueError(f"dz_encode returned {status}")
        chunk = out.raw[:size.value]
        y = np.empty_like(x)
        status = self.lib.dz_decode(self.context, chunk, len(chunk), y.ctypes.data, y.nbytes, None)
        if status or not np.array_equal(x, y):
            raise ValueError(f"the chunk does not decode to its values (status {status})")
        return chunk


def load(recording):
    x = np.load(manifest.data_dir() / "segments" / recording / "p50.npy", mmap_mode="r")[:30000]
    return np.ascontiguousarray(x)


NO_MAP = dict(value_map=0, predictor=0, mode=0)      # time differences of the values
MAP_ONLY = dict(predictor=0, mode=0)                 # time differences of the codes


def maps_data(library, reference):
    out = {}
    for kind, recording, channel in (("ranks", RANKS_RECORDING, RANKS_CHANNEL), ("step", STEP_RECORDING, STEP_CHANNEL)):
        x = load(recording)
        mapped = library.encode(x, **MAP_ONLY)
        header = reference.parse_header(mapped)
        if header.value_map != {"ranks": reference.MAP_RANKS, "step": reference.MAP_STEP}[kind]:
            raise ValueError(f"the library chose value map {header.value_map} for {recording}")
        value_map, _ = reference.parse_sections(mapped, header)
        codes = value_map.codes(x.view("<u2")).view("<i2")
        stored, first, counts = np.unique(x[:, channel], return_index=True, return_counts=True)
        table = [dict(stored=int(v), code=int(codes[i, channel]), count=int(n)) for v, i, n in zip(stored, first, counts)]
        out[kind] = dict(recording=recording, channel=channel, table=table, bytes_without_map=len(library.encode(x, **NO_MAP)),
                         bytes_with_map=len(mapped))
        if kind == "ranks":
            out[kind]["shown"] = [int(v) for v in np.percentile(x[:, channel], RANKS_SHOWN)]
        else:
            steps = value_map.a / 2**reference.STEP_FRACTION_BITS
            out[kind].update(step=float(steps[channel]), exceptions=len(value_map.positions))
    return out


def signal_terms(predictor, reference, codes, residuals, channel):
    """The term of the shared signal in the prediction of `channel` in each row of a tile, and the prediction before it
    is rounded down (section 5.4 of SPEC.md, for a predictor with one signal), checked against the residuals of the
    reference decoder."""
    def shifted(total, bits):
        return int(reference.saturate(reference.shift_wrapped_sum(total, bits)))
    fraction = reference.SIGNAL_FRACTION_BITS
    positions = (np.arange(codes.shape[1]) + predictor.first) % predictor.period
    slot = predictor.slots(codes.shape[1])[channel]
    half = 2 ** (predictor.shift - 1) if predictor.shift else 0
    shared = np.zeros(reference.SIGNAL_HISTORY, dtype=np.int64)
    terms, sums = np.zeros(len(codes)), np.zeros(len(codes))
    values = codes.astype("<i2").view("<u2")
    for r in range(len(codes)):
        for s in range(predictor.period):
            signal = shifted(int(np.sum(predictor.history[s] * shared)) + 2 ** (fraction - 1), fraction)
            if s == positions[channel]:
                term = int(predictor.weights[-1, channel]) * signal
                total = int(predictor.tap_sums(values, r, np.array([channel]), slot)[0]) + term
                if shifted(total, reference.WEIGHT_FRACTION_BITS) != codes[r, channel] - residuals[r, channel]:
                    raise ValueError(f"the prediction of row {r} differs from that of the reference decoder")
                terms[r] = term / 2**reference.WEIGHT_FRACTION_BITS
                sums[r] = total / 2**reference.WEIGHT_FRACTION_BITS
            group = positions == s
            value = int(np.sum(predictor.shares[group].astype(np.int64) * residuals[r, group])) + int(predictor.feedback[s, 0]) * signal
            shared = np.concatenate([[shifted(value + half, predictor.shift)], shared[:-1]])
    return terms, sums


def predict_data(library, reference):
    x = load(RANKS_RECORDING)
    chunk = library.encode(x, predictor=-1)  # DZ_PREDICTOR_TRIAL
    header = reference.parse_header(chunk)
    modes = {entry.mode for entry in reference.parse_directory(chunk, header)}
    value_map, predictor = reference.parse_sections(chunk, header)
    if modes != {2} or header.block_rows != TILE_ROWS or predictor.signals != 1:
        raise ValueError(f"modes {modes}, tiles of {header.block_rows} rows, {predictor.signals} signals")
    first_row = PREDICT_TILE * TILE_ROWS
    tile = value_map.codes(x.view("<u2"))[first_row:first_row + TILE_ROWS]
    codes = tile.view("<i2").astype(int)
    residuals = predictor.residuals(tile).view("<i2").astype(int)
    differences = np.zeros_like(codes)
    differences[1:] = np.diff(codes, axis=0)
    # The channel whose residuals are, among those of slots with taps in the same row, closest to the median reduction.
    ratio = residuals[1:].std(axis=0) / differences[1:].std(axis=0)
    slots = predictor.slots(codes.shape[1])
    candidates = [j for j in range(48, codes.shape[1] - 48)
                  if sum(lag == 0 for _, lag in predictor.taps[slots[j]]) >= 3
                  and all(abs(delta) <= CHANNEL_REACH for delta, _ in predictor.taps[slots[j]])]
    channel = min(candidates, key=lambda j: abs(ratio[j] - np.median(ratio)))
    # The example: of the rows with a residual other than 0, little of the shared signal and a prediction that is not
    # close to an integer, the one where the prediction removes most of a time difference.
    signal, sums = signal_terms(predictor, reference, codes, residuals, channel)
    gain = np.abs(differences[:, channel]) - 2.0 * np.abs(residuals[:, channel])
    gain[(residuals[:, channel] == 0) | (np.abs(signal) > 0.5) | (np.abs(sums % 1 - 0.5) > 0.3)] = -np.inf
    row = STRIP + int(np.argmax(gain[STRIP:TILE_ROWS - STRIP]))
    taps = [dict(delta=delta, lag=lag, weight=float(predictor.weights[k, channel]) / 2**reference.WEIGHT_FRACTION_BITS,
                 value=int(codes[row - lag, channel + delta]))
            for k, (delta, lag) in enumerate(predictor.taps[slots[channel]])]
    lags = max(tap["lag"] for tap in taps)
    start = row - STRIP // 2
    return dict(
        recording=RANKS_RECORDING, channel=channel, row=first_row + row, start=first_row + start, taps=taps,
        neighborhood=codes[row - lags:row + 1, channel - CHANNEL_REACH:channel + CHANNEL_REACH + 1].tolist(),
        value=int(codes[row, channel]), residual=int(residuals[row, channel]), difference=int(differences[row, channel]),
        signal_term=float(signal[row]), sum=float(sums[row]), constant=float(predictor.offsets[channel]) / 2**reference.WEIGHT_FRACTION_BITS,
        strip_differences=differences[start:start + STRIP, channel].tolist(),
        strip_residuals=residuals[start:start + STRIP, channel].tolist(),
        channel_ratio=float(ratio[channel]), median_ratio=float(np.median(ratio)),
        sd_differences=float(np.median(differences[1:].std(axis=0))), sd_residuals=float(np.median(residuals[1:].std(axis=0))),
        bytes_difference=len(library.encode(x, **MAP_ONLY)), bytes_haar=len(library.encode(x, predictor=0, mode=1)),
        bytes_predict=len(chunk), bytes_values=x.nbytes)


def minus(v, digits=0):
    return f"{v:.{digits}f}".replace("-", "−")


class Svg:
    def __init__(self, colors):
        self.c, self.parts = colors, []

    def text(self, x, y, s, size=12, fill="gray", anchor="start", weight=400):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.c.get(fill, fill)}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def label(self, y, title, *lines):
        self.text(16, y, title, 13, "ink", weight=600)
        for i, line in enumerate(lines):
            self.text(16, y + 17 + 15 * i, line, 11.5)

    def rect(self, x, y, w, h, fill, r=0, stroke=None):
        extra = f' stroke="{stroke}" stroke-width="2"' if stroke else ""
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{max(h, 0):.2f}" rx="{r}" fill="{fill}"{extra}/>')

    def line(self, points, color, width=1):
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def blue(self, alpha=1):
        return f"rgba({self.c['blue']},{alpha})"

    def size_bars(self, y, rows, name_width=158, bar_width=340):
        """Bars of sizes in bytes. rows holds the name, the size and the fill of each."""
        largest = max(size for _, size, _ in rows)
        for i, (name, size, fill) in enumerate(rows):
            top = y + 24 * i
            width = bar_width * size / largest
            self.text(LEFT, top + 12, name, 12)
            self.rect(LEFT + name_width, top, width, 16, fill, 2)
            self.text(LEFT + name_width + width + 8, top + 12, f"{size / 1000:,.0f} kB", 12, "ink")

    def html(self, height):
        return (f'<!DOCTYPE html><meta charset="utf-8"><body style="margin:0;background:{self.c["bg"]}">'
                f'<svg width="{WIDTH}" height="{height}" style="display:block;font-family:Inter,system-ui,-apple-system,sans-serif">'
                f'{"".join(self.parts)}</svg></body>')


def map_rows(svg, top, data, shown, stored_x, code_x, stored_width, code_width, stored_ticks, code_ticks, titles):
    """A histogram of the stored values, lines from each value to its code, and a histogram of the codes."""
    tall, fan = 92, 46
    base, code_base = top + tall, top + tall + 24 + fan + tall
    largest = max(row["count"] for row in shown)
    svg.label(top + tall - 38, *titles[0])
    svg.label(code_base - 38, *titles[1])
    for row in shown:
        h = tall * row["count"] / largest
        sx, cx = stored_x(row["stored"]), code_x(row["code"])
        svg.rect(sx - stored_width / 2, base - max(h, 1), stored_width, max(h, 1), svg.c["gray"], 1)
        svg.line([(sx, base + 22), (cx, base + 22 + fan), (cx, code_base - max(h, 1) - 2)], svg.c["line"], 0.75)
        svg.rect(cx - code_width / 2, code_base - max(h, 1), code_width, max(h, 1), svg.blue(), 1)
    svg.line([(LEFT, base + .5), (RIGHT, base + .5)], svg.c["gray"])
    svg.line([(LEFT, code_base + .5), (RIGHT, code_base + .5)], svg.c["gray"])
    for v in stored_ticks:
        svg.text(stored_x(v), base + 16, minus(v), 11, anchor="middle")
    for v in code_ticks:
        svg.text(code_x(v), code_base + 16, minus(v), 11, anchor="middle")
    return base, code_base


def draw_maps(data, colors):
    svg = Svg(colors)
    d = data["ranks"]
    low, high = d["shown"]
    table = [row for row in d["table"] if low <= row["stored"] <= high]
    pitch = (RIGHT - LEFT) / (high - low + 1)
    middle = (LEFT + RIGHT) / 2
    center = (table[0]["code"] + table[-1]["code"]) / 2
    used = {row["stored"] for row in table}
    ticks = range(-(-low // 10) * 10, high + 1, 10)
    def stored_x(v):
        return LEFT + (v - low + .5) * pitch
    base, bottom = map_rows(
        svg, 14, d, table, stored_x, lambda k: middle + (k - center) * pitch, pitch - 1.4, pitch - 1.4,
        ticks, range(-20, 31, 10),
        [("Stored values", f"channel {d['channel']}", "orange: never occurs"), ("Ranks", "positions among the", "values that occur")])
    for v in range(low, high + 1):
        if v not in used:
            svg.rect(stored_x(v) - pitch / 2 + .7, base - 5, pitch - 1.4, 5, colors["orange"], 1)
    svg.label(bottom + 48, "Compressed", "1 s, 384 channels")
    svg.size_bars(bottom + 36, [("stored values", d["bytes_without_map"], colors["gray"]), ("ranks", d["bytes_with_map"], svg.blue())])

    d = data["step"]
    shown = [row for row in d["table"] if abs(row["code"]) <= STEP_CODES]
    low, high = shown[0]["stored"], shown[-1]["stored"]
    top = bottom + 128
    svg.line([(16, top - 22), (RIGHT, top - 22)], colors["line"])
    scale = (RIGHT - LEFT - 36) / (high - low)
    _, bottom = map_rows(
        svg, top, d, shown, lambda v: LEFT + 18 + (v - low) * scale, lambda k: middle + k * 18, 3.2, 16,
        [row["stored"] for row in shown], [row["code"] for row in shown],
        [("Rescaled values", f"channel {d['channel']} of", "another recording"), ("Steps", f"multiples of {d['step']:.2f},", "plus an offset")])
    svg.label(bottom + 48, "Compressed", "1 s, 384 channels")
    svg.size_bars(bottom + 36, [("rescaled values", d["bytes_without_map"], colors["gray"]), ("steps", d["bytes_with_map"], svg.blue())])
    height = bottom + 96
    return svg.html(height), height


def draw_predict(d, colors):
    svg = Svg(colors)
    grid = d["neighborhood"]
    taps = {(tap["lag"], tap["delta"]): tap for tap in d["taps"]}
    lags = len(grid) - 1
    cell_w, cell_h = (RIGHT - LEFT) / len(grid[0]), 38
    top = 34
    strongest = max(abs(tap["weight"]) for tap in d["taps"])
    svg.text(LEFT - 10, 20, "channel", 11.5, anchor="end")
    for i in range(len(grid[0])):
        delta = i - CHANNEL_REACH
        svg.text(LEFT + (i + .5) * cell_w, 20, str(d["channel"] + delta), 11.5, "ink" if delta == 0 else "gray", "middle",
                 600 if delta == 0 else 400)
    for r, row in enumerate(grid):
        lag = lags - r
        y = top + r * cell_h
        name = "Same sample" if lag == 0 else "1 sample earlier" if lag == 1 else f"{lag} samples earlier"
        svg.text(16, y + 23, name, 13, "ink", weight=600)
        for i, value in enumerate(row):
            delta = i - CHANNEL_REACH
            x = LEFT + i * cell_w
            tap = taps.get((lag, delta))
            target = lag == 0 and delta == 0
            if target:
                svg.rect(x + 2, y + 2, cell_w - 4, cell_h - 4, colors["bg"], 3, colors["orange"])
                svg.text(x + cell_w / 2, y + 23, minus(value), 13, "ink", "middle", 700)
            elif tap:
                strong = abs(tap["weight"]) / strongest
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, colors["cell"], 3)
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, svg.blue(round(.12 + .5 * strong, 3)), 3)
                svg.text(x + cell_w / 2, y + 16, minus(value), 12, "ink", "middle", 600)
                svg.text(x + cell_w / 2, y + 30, f"×{minus(tap['weight'], 2)}", 10.5, "ink", "middle")
            else:
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, colors["cell"], 3)
                svg.text(x + cell_w / 2, y + 23, minus(value), 12, "faint", "middle")
    y = top + len(grid) * cell_h + 30
    prediction = d["value"] - d["residual"]
    svg.label(y, "Prediction")
    weighted = sum(tap["weight"] * tap["value"] for tap in d["taps"])
    svg.text(LEFT, y, f"The {len(d['taps'])} weighted values give {minus(weighted, 1)}, a shared signal {minus(d['signal_term'], 1)}, "
             f"a constant {minus(d['constant'], 1)}: {minus(d['sum'], 1)} in all, rounded down to {minus(prediction)}.", 12.5, "ink")
    svg.text(LEFT, y + 18, f"The value is {minus(d['value'])}, so the residual is {minus(d['residual'])}. "
             f"The time difference is {minus(d['difference'])}.", 12.5, "ink")
    y += 18

    limit = max(map(abs, d["strip_differences"] + d["strip_residuals"]))
    half = 40
    pitch = (RIGHT - LEFT) / STRIP
    y += 28
    for title, lines, values, fill in (
            ("Time differences", (f"channel {d['channel']}", f"{STRIP} samples"), d["strip_differences"], colors["gray"]),
            ("Residuals", ("same samples", "same scale"), d["strip_residuals"], svg.blue())):
        zero = y + half
        svg.label(zero - 10, title, *lines)
        for i, v in enumerate(values):
            h = half * abs(v) / limit
            marked = d["start"] + i == d["row"]
            svg.rect(LEFT + i * pitch + 1, zero - h if v > 0 else zero, pitch - 2, h, colors["orange"] if marked else fill, 1)
        svg.line([(LEFT, zero), (RIGHT, zero)], colors["gray"])
        y += 2 * half + 14
    y += 14
    svg.label(y + 12, "Compressed", "1 s, 384 channels,", "after ranks")
    svg.size_bars(y, [("time differences", d["bytes_difference"], colors["gray"]),
                      ("Haar transform", d["bytes_haar"], colors["gray"]), ("prediction", d["bytes_predict"], svg.blue())])
    height = int(y + 88)
    return svg.html(height), height


def render(html, height, png):
    with tempfile.TemporaryDirectory() as t:
        page = Path(t) / "figure.html"
        page.write_text(html, encoding="utf-8")
        root = ["--no-sandbox"] if hasattr(os, "geteuid") and os.geteuid() == 0 else []
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", *root, "--force-device-scale-factor=2",
                        f"--window-size={WIDTH},{height}", f"--screenshot={png}", page.as_uri()], capture_output=True, check=True)
    print(f"wrote {png} ({WIDTH}x{height} css px)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deltazig", type=Path, default=ROOT.parent / "deltazig", help="a clone of the deltazig repository")
    ap.add_argument("--out", type=Path, help="the directory of the figures (default: docs/ of the clone)")
    ap.add_argument("--json", type=Path, default=ROOT / "results" / "format_figures.json")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.deltazig.resolve() / "reference"))
    import deltazig_reference as reference

    name = "libdeltazig.dylib" if sys.platform == "darwin" else "libdeltazig.so"
    library = Library(os.environ.get("DELTAZIG_LIBRARY", args.deltazig.resolve() / "c" / "build" / name))
    data = maps_data(library, reference)
    data["predict"] = predict_data(library, reference)
    args.json.write_text(json.dumps(data, indent=1) + "\n")
    out = (args.out or args.deltazig / "docs").resolve()
    for suffix, colors in COLORS.items():
        render(*draw_maps(data, colors), out / f"deltazig-maps{suffix}.png")
        render(*draw_predict(data["predict"], colors), out / f"deltazig-predict{suffix}.png")


if __name__ == "__main__":
    main()
