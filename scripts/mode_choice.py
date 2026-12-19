"""Estimate deltazig's ratio and encoding speed when its mode is chosen with sparser trials or once per recording.

The benchmark's deltazig-sampled configuration tries both modes on the first chunk of each segment, so it pays for a
trial on one chunk in 10 (20 in LF and LFP series), while a writer with trial_every=64 pays for one in 64 on a long
recording. These estimates are computed from the timings of the fixed modes (deltazig for the time difference alone,
deltazig-haar for the Haar mode) on the same segments in results/raw:

- The mode chosen in a segment is the fixed mode whose compressed size equals that of deltazig-sampled.
- A trial chunk is compressed in both modes, so with a trial every k chunks a segment of n chunks is estimated to take
  T_chosen + T_other / k to encode, where T is the time to encode the whole segment in one mode. With k = n, which is
  the benchmark's spacing, the estimate is checked against the measured deltazig-sampled time.
- "once" uses the mode chosen in the recording's first segment for all its segments, and the time of the one trial
  is left out, because it is one chunk among thousands in a recording of an hour. Its ratio and both speeds are those
  of that mode alone.

Usage: python scripts/mode_choice.py [--every 64] [--out results/mode_choice.csv]

Writes one row per multichannel recording and prints for each group the harmonic mean of the ratios and the median
encoding speeds.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["Neuropixels AP band", "Wideband, other probes", "Neuropixels LF band", "LFP, other probes",
          "Neuropixels AP band, rescaled", "Not as acquired"]
MODES = {"deltazig": "time", "deltazig-haar": "haar"}
FIELDS = ["group", "recording", "modes", "raw_bytes", "ratio_time", "ratio_sampled", "ratio_once",
          "encode_mb_s_time", "encode_mb_s_sampled", "encode_mb_s_model", "encode_mb_s_every", "encode_mb_s_once",
          "decode_mb_s_sampled", "decode_mb_s_once"]


def recording_row(rows, every):
    seg = defaultdict(dict)
    for r in rows:
        if r["codec"] in ("deltazig", "deltazig-haar", "deltazig-sampled"):
            seg[r["position"]][r["codec"]] = r
    positions = sorted(seg)
    chosen = []
    for p in positions:
        s = seg[p]
        size = s["deltazig-sampled"]["compressed_bytes"]
        match = [c for c in MODES if s[c]["compressed_bytes"] == size]
        if not match:
            raise ValueError(f"{rows[0]['recording']} p{p}: deltazig-sampled matches neither fixed mode")
        chosen.append(match[0])
    raw = sum(seg[p]["deltazig"]["raw_bytes"] for p in positions)
    model = every_s = 0.0
    for p, c in zip(positions, chosen):
        other = "deltazig-haar" if c == "deltazig" else "deltazig"
        n = seg[p][c]["chunks"]
        model += seg[p][c]["encode_s"] + seg[p][other]["encode_s"] / n
        every_s += seg[p][c]["encode_s"] + seg[p][other]["encode_s"] / every
    once = chosen[0]

    def total(codec, key):
        return sum(seg[p][codec][key] for p in positions)

    mb = raw / 1e6
    return dict(modes="".join(MODES[c][0].upper() for c in chosen), raw_bytes=raw,
                ratio_time=raw / total("deltazig", "compressed_bytes"),
                ratio_sampled=raw / total("deltazig-sampled", "compressed_bytes"),
                ratio_once=raw / total(once, "compressed_bytes"),
                encode_mb_s_time=mb / total("deltazig", "encode_s"),
                encode_mb_s_sampled=mb / total("deltazig-sampled", "encode_s"),
                encode_mb_s_model=mb / model, encode_mb_s_every=mb / every_s,
                encode_mb_s_once=mb / total(once, "encode_s"),
                decode_mb_s_sampled=mb / total("deltazig-sampled", "decode_s"),
                decode_mb_s_once=mb / total(once, "decode_s"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=int, default=64)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mode_choice.csv")
    a = ap.parse_args()
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    group = {r["id"]: r["group"] for r in summary["recordings"]}
    out = []
    for f in sorted((ROOT / "results" / "raw").glob("*.json")):
        rows = json.loads(f.read_text())["rows"]
        rec = rows[0]["recording"]
        if group.get(rec) not in GROUPS or not any(r["codec"] == "deltazig-haar" for r in rows):
            continue
        out.append(dict(group=group[rec], recording=rec, **recording_row(rows, a.every)))
    out.sort(key=lambda r: (GROUPS.index(r["group"]), r["recording"]))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {a.out.relative_to(ROOT)} ({len(out)} recordings)")
    print(f"{'group':32s} {'n':>2s} | ratio: time sampled  once | encode MB/s: time sampled model every-{a.every} "
          f"once | decode MB/s: sampled once")
    for g in GROUPS:
        rs = [r for r in out if r["group"] == g]
        if not rs:
            continue

        def hm(k):
            return statistics.harmonic_mean([r[k] for r in rs])

        def med(k):
            return statistics.median([r[k] for r in rs])
        print(f"{g:32s} {len(rs):2d} | {hm('ratio_time'):10.3f} {hm('ratio_sampled'):7.3f} {hm('ratio_once'):5.3f} | "
              f"{med('encode_mb_s_time'):16.0f} {med('encode_mb_s_sampled'):7.0f} {med('encode_mb_s_model'):5.0f} "
              f"{med('encode_mb_s_every'):8.0f} {med('encode_mb_s_once'):4.0f} | "
              f"{med('decode_mb_s_sampled'):19.0f} {med('decode_mb_s_once'):4.0f}")


if __name__ == "__main__":
    main()
