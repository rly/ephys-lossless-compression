"""Build docs/index.html from scripts/page_template.html and results/summary.json.

    python scripts/make_page.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads((REPO / "results" / "summary.json").read_text())
    data = json.dumps(summary, separators=(",", ":")).replace("</", "<\\/")
    html = (REPO / "scripts" / "page_template.html").read_text().replace("/*DATA*/", data)
    (REPO / "docs").mkdir(exist_ok=True)
    (REPO / "docs" / "index.html").write_text(html)
    print(f"wrote docs/index.html ({len(html) // 1024} KiB)")


if __name__ == "__main__":
    main()
