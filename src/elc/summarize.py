"""Combine the per-recording results into summary tables.

    python -m elc.summarize

Writes results/summary.csv (one row per recording and codec), results/summary.json (the same rows, the recordings,
the codecs, the group summaries and the machine), and results/benchcompress.json (records in the result format of
benchcompress, https://github.com/concept-collection/benchcompress).

Ratios are total raw bytes over total compressed bytes. Throughputs are raw bytes (10^6 per MB) per second of
single-threaded encoding or decoding. A group's summary gives, for each codec, the harmonic mean, minimum and maximum
of the per-recording ratios and the median of the per-recording throughputs. Each record of benchcompress.json carries
the time at which the last of its segments was measured, from the rows of results/raw.
"""
import csv
import json
import statistics

from . import codecs as codec_mod
from . import manifest

RESULTS = manifest.REPO / "results"


def load_rows():
    rows, env = [], None
    for f in sorted((RESULTS / "raw").glob("*.json")):
        d = json.loads(f.read_text())
        rows += d["rows"]
        env = env or d["environment"]
    return rows, env


def per_recording(rows, recs):
    out = {}
    for r in rows:
        if r["recording"] not in recs:
            continue
        k = (r["recording"], r["codec"])
        a = out.setdefault(k, dict(recording=r["recording"], codec=r["codec"], segments=0, chunks=0, raw_bytes=0,
                                   compressed_bytes=0, encode_s=0.0, decode_s=0.0, chunk_shape=r["chunk_shape"],
                                   timestamp=0.0))
        if r.get("timestamp") is None:
            raise ValueError(f"{r['recording']} {r['codec']} p{int(r['position'] * 100)}: row has no timestamp")
        a["timestamp"] = max(a["timestamp"], r["timestamp"])
        a["segments"] += 1
        for f in ("chunks", "raw_bytes", "compressed_bytes", "encode_s", "decode_s"):
            a[f] += r[f]
    for a in out.values():
        rec = recs[a["recording"]]
        a["group"] = rec.group
        a["ratio"] = a["raw_bytes"] / a["compressed_bytes"]
        a["encode_mb_s"] = a["raw_bytes"] / a["encode_s"] / 1e6
        a["decode_mb_s"] = a["raw_bytes"] / a["decode_s"] / 1e6
    return sorted(out.values(), key=lambda a: (a["recording"], a["codec"]))


def groups(table, codec_names):
    out = []
    for g in sorted({a["group"] for a in table}):
        for c in codec_names:
            sel = [a for a in table if a["group"] == g and a["codec"] == c]
            if not sel:
                continue
            ratios = [a["ratio"] for a in sel]
            # The harmonic mean of the ratios is the ratio of the group's total raw size to its total compressed size
            # when every recording contributes the same raw size, so each recording counts equally and the mean
            # follows the bytes stored.
            out.append(dict(group=g, codec=c, recordings=len(sel), ratio_hmean=statistics.harmonic_mean(ratios),
                            ratio_min=min(ratios), ratio_max=max(ratios),
                            encode_mb_s_median=statistics.median(a["encode_mb_s"] for a in sel),
                            decode_mb_s_median=statistics.median(a["decode_mb_s"] for a in sel)))
    return out


def benchcompress_records(table, env):
    """One record per recording and codec. benchcompress times one array; here the array is one chunk, so the
    sizes and times are means over all chunks, and throughputs use MiB as benchcompress does."""
    out = []
    for a in table:
        n = a["chunks"]
        rec = a["recording"]
        # Recordings that reproduce a benchcompress dataset carry its name, which already starts with "ecephys-".
        name = rec if rec.startswith("ecephys-") else f"ecephys-{rec}"
        out.append(dict(dataset=name, algorithm=a["codec"],
                        compression_ratio=a["ratio"], encode_time=a["encode_s"] / n, decode_time=a["decode_s"] / n,
                        encode_mb_per_sec=a["raw_bytes"] / a["encode_s"] / 2**20,
                        decode_mb_per_sec=a["raw_bytes"] / a["decode_s"] / 2**20,
                        original_size=a["raw_bytes"] // n, compressed_size=a["compressed_bytes"] // n,
                        array_shape=a["chunk_shape"], array_dtype="int16", timestamp=a["timestamp"],
                        system_version=env["cpu"] if env else None))
    return out


def main():
    recs = {r.id: r for r in manifest.load()}
    codecs = codec_mod.all_codecs()
    names = [c.name for c in codecs]
    rows, env = load_rows()
    table = per_recording(rows, recs)
    summary = groups(table, names)
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        cols = ["group", "recording", "codec", "segments", "chunks", "raw_bytes", "compressed_bytes", "ratio",
                "encode_mb_s", "decode_mb_s"]
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for a in table:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()})
    channels = {a["recording"]: a["chunk_shape"][1] for a in table}
    recordings = [dict(id=r.id, group=r.group, band=r.band, rate=r.rate, channels=channels.get(r.id), probe=r.probe,
                       lab=r.lab, source=r.source,
                       dandiset=r.dandiset, asset=r.asset, series=r.series, url=r.url, raw=r.raw, notes=r.notes)
                  for r in recs.values()]
    codec_info = [dict(name=c.name, family=c.family, description=c.description) for c in codecs]
    (RESULTS / "summary.json").write_text(json.dumps(dict(environment=env, recordings=recordings, codecs=codec_info,
                                                          results=table, groups=summary), indent=1))
    (RESULTS / "benchcompress.json").write_text(json.dumps(benchcompress_records(table, env), indent=1))
    for s in summary:
        print(f"{s['group']:24s} {s['codec']:28s} n={s['recordings']:2d} ratio {s['ratio_hmean']:.3f} "
              f"[{s['ratio_min']:.2f}, {s['ratio_max']:.2f}]  enc {s['encode_mb_s_median']:7.1f}  "
              f"dec {s['decode_mb_s_median']:7.1f} MB/s")


if __name__ == "__main__":
    main()
