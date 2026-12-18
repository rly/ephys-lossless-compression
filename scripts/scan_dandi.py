"""Find DANDI recordings that hold raw high-rate extracellular data.

For every public dandiset whose metadata lists an ElectricalSeries, the
largest NWB files are opened over HTTP (metadata and timestamps only), and
every ElectricalSeries under /acquisition is described: shape, dtype,
sampling rate, conversion, filters, devices and species. A series is a
candidate when its rate is at least 15 kHz and it has at least two channels.

    python scripts/scan_dandi.py --workers 12
"""

import argparse
import csv
import json
import multiprocessing as mp
import signal
from pathlib import Path

import h5py
import numpy as np
import remfile
import requests

API = "https://api.dandiarchive.org/api"
ROOT = Path(__file__).resolve().parents[1]
MIN_RATE = 15000.0
FILTER_NAMES = {1: "gzip", 32001: "blosc", 32004: "lz4", 32015: "zstd", 32026: "blosc2", 2: "shuffle"}


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 4:
                raise


def dandisets():
    out, url, params = [], f"{API}/dandisets/", {"page_size": 200, "empty": "false", "embargoed": "false"}
    while url:
        d = get(url, **params)
        out += [x["identifier"] for x in d["results"]]
        url, params = d["next"], {}
    return out


def dandiset_info(did):
    m = get(f"{API}/dandisets/{did}/versions/draft/info/")["metadata"]
    s = m.get("assetsSummary", {})
    return {
        "dandiset": did,
        "name": m.get("name"),
        "license": ";".join(m.get("license", [])),
        "species": ";".join(x["name"] for x in s.get("species", [])),
        "variables": s.get("variableMeasured", []),
        "bytes": s.get("numberOfBytes", 0),
    }


def largest_nwb(did, n):
    assets, url, params = [], f"{API}/dandisets/{did}/versions/draft/assets/", {"page_size": 1000}
    while url:
        d = get(url, **params)
        assets += d["results"]
        url, params = d["next"], {}
    nwb = [a for a in assets if a["path"].endswith(".nwb")]
    nwb.sort(key=lambda a: -a["size"])
    return nwb[:n], len(assets)


def filters(ds):
    plist = ds.id.get_create_plist()
    out = []
    for i in range(plist.get_nfilters()):
        code, _, vals, _ = plist.get_filter(i)
        name = FILTER_NAMES.get(code, str(code))
        out.append(f"{name}-{vals[0]}" if code == 1 else name)
    return out


def rate_of(g):
    if "starting_time" in g:
        return float(g["starting_time"].attrs.get("rate", np.nan))
    if "timestamps" in g:
        t = g["timestamps"][:2001]
        d = np.diff(t)
        if d.size and np.median(d) > 0:
            return float(1 / np.median(d))
    return float("nan")


def text(x):
    if isinstance(x, bytes):
        return x.decode(errors="replace")
    return str(x)


def describe_file(asset):
    url = requests.head(f"{API}/assets/{asset['asset_id']}/download/", allow_redirects=False, timeout=60).headers["Location"]
    f = h5py.File(remfile.File(url), "r")
    devices = []
    for k, v in f.get("general/devices", {}).items():
        attrs = {a: text(v.attrs[a]) for a in ("description", "manufacturer") if a in v.attrs}
        devices.append(f"{k}: {attrs.get('manufacturer', '')} {attrs.get('description', '')}".strip()[:160])
    species = text(f["general/subject/species"][()]) if "general/subject/species" in f else ""
    series = []

    def walk(g, prefix):
        for k, v in g.items():
            if not isinstance(v, h5py.Group):
                continue
            nt = text(v.attrs.get("neurodata_type", ""))
            if "ElectricalSeries" in nt and "data" in v:
                d = v["data"]
                series.append({
                    "path": prefix + k,
                    "type": nt,
                    "shape": list(d.shape),
                    "dtype": str(d.dtype),
                    "chunks": list(d.chunks) if d.chunks else None,
                    "filters": filters(d),
                    "rate": rate_of(v),
                    "conversion": float(d.attrs.get("conversion", 1.0)),
                    "filtering": text(v.attrs.get("filtering", v["filtering"][()] if "filtering" in v else ""))[:160],
                    "description": text(v.attrs.get("description", ""))[:160],
                })
            else:
                walk(v, prefix + k + "/")

    walk(f["acquisition"], "acquisition/") if "acquisition" in f else None
    return {"devices": devices, "subject_species": species, "series": series}


def _alarm(signum, frame):
    raise TimeoutError


def scan(did, n_files, timeout):
    signal.signal(signal.SIGALRM, _alarm)
    rec = {"dandiset": did}
    try:
        rec.update(dandiset_info(did))
        if not any("ElectricalSeries" in v for v in rec["variables"]):
            rec["skipped"] = "no ElectricalSeries in metadata"
            return rec
        assets, rec["n_assets"] = largest_nwb(did, n_files)
        rec["files"] = []
        for a in assets:
            entry = {"path": a["path"], "asset_id": a["asset_id"], "size": a["size"]}
            signal.alarm(timeout)
            try:
                entry.update(describe_file(a))
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"[:200]
            finally:
                signal.alarm(0)
            rec["files"].append(entry)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    return rec


def _scan(args):
    return scan(*args)


def rows(records):
    for r in records:
        for f in r.get("files", []):
            for s in f.get("series", []):
                ch = s["shape"][1] if len(s["shape"]) > 1 else 1
                yield {
                    "dandiset": r["dandiset"],
                    "candidate": s["rate"] >= MIN_RATE and ch >= 2,
                    "name": (r.get("name") or "")[:80],
                    "species": f.get("subject_species") or r.get("species"),
                    "license": r.get("license"),
                    "asset_path": f["path"],
                    "asset_id": f["asset_id"],
                    "file_gb": round(f["size"] / 1e9, 2),
                    "series": s["path"],
                    "channels": ch,
                    "samples": s["shape"][0],
                    "rate": round(s["rate"], 2) if s["rate"] == s["rate"] else "",
                    "dtype": s["dtype"],
                    "conversion": s["conversion"],
                    "filters": "+".join(s["filters"]) or "none",
                    "filtering": s["filtering"],
                    "devices": " | ".join(f.get("devices", []))[:300],
                }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--files", type=int, default=3, help="largest NWB files to open per dandiset")
    p.add_argument("--timeout", type=int, default=180, help="seconds allowed per file")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "dandi_scan")
    a = p.parse_args()
    ids = dandisets()
    print(f"{len(ids)} dandisets")
    records = []
    with mp.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_scan, [(d, a.files, a.timeout) for d in ids]), 1):
            records.append(r)
            if i % 50 == 0:
                print(f"{i}/{len(ids)}", flush=True)
    records.sort(key=lambda r: r["dandiset"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".jsonl"), "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    table = list(rows(records))
    with open(a.out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    cand = {t["dandiset"] for t in table if t["candidate"]}
    with_es = sum(1 for r in records if "files" in r)
    errors = sum(1 for r in records for f in r.get("files", []) if "error" in f) + sum(1 for r in records if "error" in r)
    print(f"{with_es} dandisets with ElectricalSeries; {len(cand)} with a candidate raw series; {errors} errors")


if __name__ == "__main__":
    main()
