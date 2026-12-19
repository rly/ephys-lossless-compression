"""Build docs/index.html from scripts/page_template.html, results/summary.json and results/explainer.json.

    python scripts/make_page.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Configurations reported in the draft but not shown on the page. Next to the deltazig configurations the page
# shows, each is on no group's Pareto frontier, or on one only by a margin smaller than the timing noise, so it
# would add a point to the chart without changing the trade-offs it shows.
HIDDEN_CODECS = {"deltazig-auto", "deltazig-haar", "deltazig-1ch"}


def main():
    summary = json.loads((REPO / "results" / "summary.json").read_text())
    summary["codecs"] = [c for c in summary["codecs"] if c["name"] not in HIDDEN_CODECS]
    for key in ("results", "groups"):
        summary[key] = [r for r in summary[key] if r["codec"] not in HIDDEN_CODECS]
    data = json.dumps(summary, separators=(",", ":")).replace("</", "<\\/")
    explainer = (REPO / "results" / "explainer.json").read_text().replace("</", "<\\/")
    html = (REPO / "scripts" / "page_template.html").read_text().replace("/*DATA*/", data).replace("/*EXPLAINER*/", explainer)
    (REPO / "docs").mkdir(exist_ok=True)
    (REPO / "docs" / "index.html").write_text(html)
    print(f"wrote docs/index.html ({len(html) // 1024} KiB)")


if __name__ == "__main__":
    main()
