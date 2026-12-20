"""Render static figures of the page's explanation of deltazig and muxpred, for the documentation of the deltazig
format and the README of muxpred.

    python scripts/readme_figures.py [NAME ...] [--deltazig-dir ../deltazig/docs] [--muxpred-dir ../muxpred/docs]

With names (such as deltazig-haar), only those figures are rendered.

Each figure is taken from docs/index.html: the page is loaded in headless Chrome, the figure is set to the step it
shows, its elements are moved into an otherwise empty page, and a screenshot is taken at twice the pixel density, once
with the light and once with the dark color scheme. The first run measures each figure's height and the second takes
the screenshot at that height. Set CHROME to the Chrome executable if it is not in the default macOS location.
"""
import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
WIDTH = 800

# For each figure: the script, run in the page, that sets the figure up and returns the elements to show. click(id, i)
# presses the i-th button of a button group, each step runs after the page's animations from the previous step have
# finished, and the steps object holds elements a step keeps for a later one.
FIGURES = {
    "deltazig-bytes": ("steps => [() => click('dz-steps', 3), () => { steps.a = clone('#dz-svg'); click('dz-steps', 5); }, "
                      "() => [steps.a, clone('#dz-svg')]]"),
    "deltazig-tiles": ("steps => [() => f.contentWindow.drawDzGrid('one'), () => { const a = clone('#dz-grid'); "
                      "f.contentWindow.drawDzGrid('all'); "
                      "return [heading('Tiles one channel wide'), a, heading('Tiles of all channels'), clone('#dz-grid')]; }]"),
    "deltazig-haar": "steps => [() => click('hr-steps', 2), () => [clone('#hr-svg')]]",
    "muxpred-slots": "steps => [() => click('mx-steps', 0), () => [clone('#mx-svg')]]",
    "muxpred-stages": ("steps => [() => click('mx-steps', 2), () => { steps.a = clone('#mx-svg'); click('mx-steps', 3); }, "
                       "() => [tiles(), heading('After prediction from the channel\\'s own past'), steps.a, "
                       "heading('After prediction from other channels'), clone('#mx-svg')]]"),
}

HARNESS = """<!DOCTYPE html><html><body style="margin:0">
<iframe id="f" src="{page}" style="width:{width}px;height:{height}px;border:0;display:block"></iframe>
<pre id="out"></pre>
<script>
const f = document.getElementById("f");
f.onload = () => {{
  const d = f.contentDocument;
  const click = (id, i) => d.querySelectorAll("#" + id + " button")[i].click();
  const clone = sel => {{
    const c = d.querySelector(sel).cloneNode(true);
    c.removeAttribute("id");
    if (c.tagName !== "svg") return c;
    const w = d.createElement("div");
    w.className = "chart";
    w.append(c);
    return w;
  }};
  const heading = t => {{ const h = d.createElement("h4"); h.className = "sub"; h.textContent = t; return h; }};
  const tiles = () => {{ const t = clone("#mx-tiles"); t.querySelectorAll(".on").forEach(e => e.classList.remove("on")); return t; }};
  const steps = {{}};
  const plan = ({plan})(steps);
  const run = i => {{
    const r = plan[i]();
    if (i < plan.length - 1) {{ setTimeout(() => run(i + 1), 800); return; }}
    const main = d.querySelector("main");
    [...main.children].forEach(c => c.style.display = "none");
    const w = d.createElement("div");
    w.style.cssText = "width:{inner}px;padding:8px 0";
    r.forEach(e => w.append(e));
    main.append(w);
    main.style.padding = "0 0 0 {pad}px";
    d.getElementById("tooltip").style.display = "none";
    f.contentWindow.scrollTo(0, 0);
    document.getElementById("out").textContent = "HEIGHT=" + Math.ceil(w.getBoundingClientRect().bottom);
  }};
  run(0);
}};
</script></body></html>"""


def chrome(args):
    return subprocess.run([CHROME, "--headless", "--disable-gpu", "--allow-file-access-from-files", "--hide-scrollbars",
                           "--virtual-time-budget=6000", *args], capture_output=True, text=True, check=True)


def render(name, out_dir, tmp):
    page = (ROOT / "docs" / "index.html").as_uri()
    pad = 16
    for scheme, suffix in (("light", ""), ("dark", "-dark")):
        # Chrome otherwise follows the system appearance; preferredColorScheme 1 is light.
        flags = ["--force-dark-mode"] if scheme == "dark" else ["--blink-settings=preferredColorScheme=1"]
        height = 3000
        for measuring in (True, False):
            html = HARNESS.format(page=page, width=WIDTH, height=height, plan=FIGURES[name], inner=WIDTH - 2 * pad, pad=pad)
            harness = tmp / f"{name}-{scheme}.html"
            harness.write_text(html)
            if measuring:
                dom = chrome([*flags, "--dump-dom", harness.as_uri()]).stdout
                height = int(re.search(r"HEIGHT=(\d+)", dom).group(1)) + 8
            else:
                png = out_dir / f"{name}{suffix}.png"
                chrome([*flags, "--force-device-scale-factor=2", f"--window-size={WIDTH},{height}",
                        f"--screenshot={png}", harness.as_uri()])
                print(f"wrote {png} ({WIDTH}x{height} css px)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"figures to render, of {', '.join(FIGURES)} (default: all)")
    ap.add_argument("--deltazig-dir", type=Path, default=ROOT.parent / "deltazig" / "docs")
    ap.add_argument("--muxpred-dir", type=Path, default=ROOT.parent / "muxpred" / "docs")
    args = ap.parse_args(argv)
    unknown = [name for name in args.names if name not in FIGURES]
    if unknown:
        ap.error(f"unknown figures: {', '.join(unknown)}")
    with tempfile.TemporaryDirectory() as t:
        for name in args.names or FIGURES:
            out = args.deltazig_dir if name.startswith("deltazig") else args.muxpred_dir
            out.mkdir(parents=True, exist_ok=True)
            render(name, out, Path(t))


if __name__ == "__main__":
    main()
