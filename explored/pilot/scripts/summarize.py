"""Summarize bench.py JSON results as a markdown table."""
import json
import sys
from pathlib import Path

rows = []
for p in Path(sys.argv[1]).glob("*.json"):
    r = json.loads(p.read_text())
    segs = r["rows"]
    raw = sum(s["raw"] for s in segs)
    out = dict(codec=r["codec"])
    for sess in ("CSHL047", "ZAD025"):
        ss = [s for s in segs if s["seg"].startswith(sess)]
        out[sess] = sum(s["raw"] for s in ss) / sum(s["comp"] for s in ss)
    ratios = [s["raw"] / s["comp"] for s in segs]
    out["all"] = raw / sum(s["comp"] for s in segs)
    out["min"], out["max"] = min(ratios), max(ratios)
    out["enc"] = raw / sum(s["enc"] for s in segs) / 1e6
    out["dec"] = raw / sum(s["dec"] for s in segs) / 1e6
    rows.append(out)

rows.sort(key=lambda r: -r["all"])
print("| Codec | Ratio, all | Ratio, CSHL047 | Ratio, ZAD025 | Segment range | Encode MB/s | Decode MB/s |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['codec']} | {r['all']:.2f} | {r['CSHL047']:.2f} | {r['ZAD025']:.2f} | {r['min']:.2f} to {r['max']:.2f} | {r['enc']:.0f} | {r['dec']:.0f} |")
