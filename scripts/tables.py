"""Write the paper's tables as Markdown to paper/tables.md, from results/summary.json and results/bounds.json.

    python scripts/tables.py
"""
import contextlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GROUPS = ["Neuropixels 1.0 AP band", "Neuropixels 2.0", "Wideband, other probes", "Neuropixels LF band", "LFP, other probes", "Neuropixels 1.0 AP band, rescaled", "Neuropixels 2.0, rescaled", "Neuropixels LF band, rescaled", "Not as acquired", "Single channels (benchcompress)"]

# The download links of figshare files do not contain the article's number.
FIGSHARE = {"UCL Cortexlab": "UCL Research Data Repository 24411841", "Steinmetz": "Figshare 14024495"}

def main():
    out = REPO / "paper" / "tables.md"
    with open(out, "w") as f, contextlib.redirect_stdout(f):
        write_tables()
    print(f"wrote {out.relative_to(REPO)}")


def write_tables():
    s = json.loads((REPO / "results" / "summary.json").read_text())
    chans = {a["recording"]: a["chunk_shape"][1] for a in s["results"]}
    print("Table 1. Recordings.\n")
    print("| Recording | Group | Probe | Channels | Rate (Hz) | Source |")
    print("|---|---|---|---|---|---|")
    for g in GROUPS:
        for r in s["recordings"]:
            if r["group"] != g:
                continue
            if r["source"] == "dandi":
                src = f"DANDI {r['dandiset']}"
            elif "aind-open-data" in r["url"]:
                src = "AIND open data (AWS)"
            elif "aind-benchmark-data" in r["url"]:
                src = "AIND ephys compression benchmark (AWS)"
            elif "allen-brain-observatory" in r["url"]:
                src = "Allen Brain Observatory (AWS)"
            elif "figshare.com" in r["url"]:
                src = FIGSHARE[r["lab"]]
            elif "zenodo.org/" in r["url"] and "/records/" in r["url"]:
                src = f"Zenodo {r['url'].split('/records/')[1].split('/')[0]}"
            else:
                raise ValueError(f"{r['id']}: no source label for {r['url']}")
            print(f"| {r['id']} | {g} | {r['probe']} | {chans.get(r['id'], '')} | {r['rate']:.0f} | {src} |")
    print()
    for g in GROUPS:
        rows = sorted((x for x in s["groups"] if x["group"] == g), key=lambda x: -x["ratio_hmean"])
        if not rows:
            continue
        print(f"{g} ({max(x['recordings'] for x in rows)} recordings).\n")
        print("| Codec | Recordings | Ratio, harmonic mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |")
        print("|---|---|---|---|---|---|")
        for x in rows:
            print(f"| {x['codec']} | {x['recordings']} | {x['ratio_hmean']:.2f} | {x['ratio_min']:.2f} to {x['ratio_max']:.2f} | "
                  f"{x['encode_mb_s_median']:,.0f} | {x['decode_mb_s_median']:,.0f} |")
        print()
    bounds = REPO / "results" / "bounds.json"
    if bounds.exists():
        b = json.loads(bounds.read_text())
        print("Order-0 entropy bounds (compression ratio of an ideal memoryless coder).\n")
        print("| Recording | Raw | First difference | LPC 16 |")
        print("|---|---|---|---|")
        for r in b:
            q = r["ratio"]
            print(f"| {r['recording']} | {q['raw']:.2f} | {q['diff']:.2f} | {q['lpc16']:.2f} |")


if __name__ == "__main__":
    main()
