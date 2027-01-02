"""Choose the files of other_datasets.toml from the listings of the public archives, and print them as JSON.

    python scripts/choose_other_files.py [dataset ids ...]

The choice looks at names, types and shapes only, never at a compressed size. The eligible files of a dataset are sorted
by name. The files for tuning come from the first half of the list and the files for testing from the second half. The
files of a reserved dataset, which is used for testing only, come from the whole list. k files are taken at the
positions (i + 0.5) / k of their part of the list, for i from 0 to k - 1. If a file at such a position turns out not to
be eligible once it is opened, the next one in the list is taken. The images of a Cell Painting plate are the exception
(see cell_painting).

The archives grow, so a later run can print other files than those in other_datasets.toml, which is the list that
counts. Datasets that are one array (National Water Model, MUR, Pancreas-CT and MOLA) have no files to choose.
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import remfile
import requests

HTTP = requests.Session()
HTTP.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
DANDI = "https://api.dandiarchive.org/api"
OOI = "http://piweb.ooirsn.uw.edu/das/data/Optasense/"


def get(url, **params):
    r = HTTP.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r


def s3(bucket, prefix, delimiter="/"):
    """The prefixes and keys below `prefix`, sorted."""
    prefixes, keys, token = [], [], {}
    # the certificate of the usual address does not cover a bucket with a dot in its name
    host = f"https://s3.amazonaws.com/{bucket}" if "." in bucket else f"https://{bucket}.s3.amazonaws.com/"
    while True:
        text = get(host, **{"list-type": 2, "prefix": prefix, "delimiter": delimiter}, **token).text
        prefixes += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", text)
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        more = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not more:
            return sorted(prefixes), sorted(keys)
        token = {"continuation-token": more[1].replace("&amp;", "&")}


def spaced(items, k, eligible=lambda item: item):
    """k items at the positions (i + 0.5) / k, each moved on to the next one for which `eligible` gives a result."""
    out = []
    for i in range(k):
        for item in items[int((i + 0.5) / k * len(items)):]:
            found = eligible(item)
            if found and found not in out:
                out.append(found)
                break
        else:
            raise ValueError("no eligible file at or after this position")
    return out


def halves(items, k, eligible=lambda item: item):
    middle = len(items) // 2
    return dict(eligible=len(items), tune=spaced(items[:middle], k, eligible), test=spaced(items[middle:], k, eligible))


def reserved(items, k, eligible=lambda item: item):
    return dict(eligible=len(items), test=spaced(items, k, eligible))


def dandi_assets(dandiset):
    url, out = f"{DANDI}/dandisets/{dandiset}/versions/draft/assets/?page_size=1000&glob=*.nwb", []
    while url:
        page = get(url).json()
        out += page["results"]
        url = page["next"]
    return sorted(out, key=lambda a: a["path"])


def movie(series, dtype, minimum):
    """Whether an NWB file holds /acquisition/<series> with this type and at least this shape."""
    def eligible(asset):
        with h5py.File(remfile.File(f"{DANDI}/assets/{asset['asset_id']}/download/"), "r") as f:
            if f"acquisition/{series}/data" not in f:
                return None
            d = f[f"acquisition/{series}/data"]
            ok = d.dtype == dtype and d.ndim == len(minimum) and all(n >= m for n, m in zip(d.shape, minimum))
            return dict(asset=asset["asset_id"], path=asset["path"], shape=d.shape, chunks=d.chunks) if ok else None
    return eligible


def ooi_das():
    """The two cables, in the configurations that have the same gauge length and sampling rate."""
    out = {}
    for role, folder in [("tune", "NorthCable/TransmitFiber/North-C1-LR-P1kHz-GL50m-Sp2m-FS200Hz_2021-11-03T15_06_51-0700/"),
                         ("test", "SouthCable/TransmitFiber/South-C1-LR-95km-P1kHz-GL50m-SP2m-FS200Hz_2021-11-01T16_09_15-0700/")]:
        files = sorted(re.findall(r'href="([^"]+\.h5)"', get(OOI + folder).text))
        out[role] = [OOI + folder + f for f in spaced(files, 1)]
    return out


def eegmmidb():
    """Run 3 of subjects recorded at 160 Hz. A few recordings are at 128 Hz."""
    def at_160_hz(subject):
        url = f"https://physionet.org/files/eegmmidb/1.0.0/{subject}/{subject}R03.edf"
        r = HTTP.get(url, headers={"Range": "bytes=0-32767"}, timeout=60)
        r.raise_for_status()
        seconds, n = float(r.content[244:252]), int(r.content[252:256])
        return url if int(r.content[256 + 216 * n:264 + 216 * n]) / seconds == 160 else None
    return halves([f"S{i:03d}" for i in range(1, 110)], 20, at_160_hz)


def demand():
    files = get("https://zenodo.org/api/records/1227121").json()["files"]
    return reserved(sorted(f["key"] for f in files if f["key"].endswith("_48k.zip")), 2)


def dandi_000951():
    # the other files of the dandiset hold behavior and no calcium imaging
    assets = [a for a in dandi_assets("000951") if a["path"].endswith("image+ophys.nwb")]
    return halves(assets, 1, movie("TwoPhotonSeries", np.int16, (1000, 128, 128)))


def dandi_001174():
    # the files of monkey Q that were opened hold frames of 320 x 200 pixels, and those of the others 1280 x 800
    assets = [a for a in dandi_assets("001174") if not a["path"].startswith("sub-Q/")]
    return reserved(assets, 2, movie("OnePhotonSeries", np.uint16, (1000, 1280, 800)))


def smartspim():
    def first_channel(prefix):
        channels = [p for p in s3("aind-open-data", prefix + "image_tile_fusing/OMEZarr/")[0] if p.endswith(".zarr/")]
        if not channels:
            return None
        array = f"https://aind-open-data.s3.amazonaws.com/{channels[0]}0"
        r = HTTP.get(array + "/.zarray", timeout=60)
        license = get(f"https://aind-open-data.s3.amazonaws.com/{prefix}data_description.json").json().get("license")
        ok = r.ok and r.json()["dtype"] in ("<u2", ">u2") and license == "CC-BY-4.0"
        return dict(url=array, **{k: r.json()[k] for k in ("shape", "chunks", "dtype")}) if ok else None
    return halves([p for p in s3("aind-open-data", "SmartSPIM_")[0] if "_stitched_" in p], 1, first_channel)


def cell_painting():
    """One plate of source 4 for each role, and 5 images of each of its 8 channels.

    Evenly spaced names repeat a few columns, fields and channels, because they line up with the layout of the plate. So
    the images taken from a channel are those whose names have the lowest SHA-256.
    """
    def images(plate):
        keys = [k for k in s3("cellpainting-gallery", plate + "Images/", "")[1] if k.endswith(".tiff")]
        channels = [[k for k in keys if f"-ch{c}sk" in k] for c in range(1, 9)]
        if not all(channels):
            return None
        return dict(plate=plate, images=[k for names in channels for k in
                                         sorted(sorted(names, key=lambda k: hashlib.sha256(k.encode()).digest())[:5])])
    batches = s3("cellpainting-gallery", "cpg0016-jump/source_4/images/")[0]
    plates = [p for b in batches for p in s3("cellpainting-gallery", b + "images/")[0]]
    return halves(plates, 1, images)


def openorganelle():
    def volume(prefix):
        name = prefix.strip("/")
        array = f"https://janelia-cosem-datasets.s3.amazonaws.com/{name}/{name}.zarr/recon-1/em/fibsem-uint8/s0"
        r = HTTP.get(array + "/.zarray", timeout=60)
        ok = r.ok and r.json()["dtype"] == "|u1" and r.json()["chunks"] == [128, 128, 128]
        return dict(url=array, shape=r.json()["shape"], chunks=r.json()["chunks"]) if ok else None
    with ThreadPoolExecutor(16) as pool:
        volumes = [v for v in pool.map(volume, s3("janelia-cosem-datasets", "")[0]) if v]
    return halves(volumes, 1)


def openneuro_ds004044():
    def first_run(subject):
        runs = [k for k in s3("openneuro.org", subject, "")[1] if k.endswith("_bold.nii.gz")]
        return f"https://s3.amazonaws.com/openneuro.org/{runs[0]}" if runs else None
    subjects = [p for p in s3("openneuro.org", "ds004044/")[0] if p.startswith("ds004044/sub-")]
    return halves(subjects, 1, first_run)


def himawari():
    """Full-disk scans of band 13 (10.4 um) on days of 2023 to 2026, at 03, 11 and 19 UTC, which are day, evening and
    night below the satellite, and of each scan 30 of its sectors."""
    root = "AHI-L2-FLDK-ISatSS/"
    months = [m for y in range(2023, 2027) for m in s3("noaa-himawari9", f"{root}{y}/")[0]]
    with ThreadPoolExecutor(16) as pool:
        days = [d for month in pool.map(lambda m: s3("noaa-himawari9", m)[0], months) for d in month]
    out = halves(days, 3)
    for role in ("tune", "test"):
        keys = []
        for day, hour in zip(out[role], ("0300", "1100", "1900")):
            sectors = [k for k in s3("noaa-himawari9", f"{day}{hour}/")[1] if "-M1C13-" in k]
            keys += spaced(sectors, 30)
        out[role] = keys
    return out


def hyperspectral(doi):
    files = get("https://dataverse.csuc.cat/api/datasets/:persistentId/", persistentId=doi).json()["data"]["latestVersion"]["files"]
    return sorted((f["dataFile"]["filename"], f["dataFile"]["id"]) for f in files if f["dataFile"]["filename"].endswith(".raw"))


def jwst():
    """Programs with a public, full-frame NIRCam imaging exposure. The first such exposure of the program is taken."""
    def exposure(program):
        for visit in s3("stpubdata", program)[0]:
            for key in s3("stpubdata", visit)[1]:
                if not re.search(r"_nrc[ab][1-4]_uncal\.fits$", key):
                    continue
                url = f"https://stpubdata.s3.amazonaws.com/{key}"
                head = HTTP.get(url, headers={"Range": "bytes=0-57599"}, timeout=60)
                cards = head.content.decode("latin1") if head.status_code == 206 else ""
                if re.search(r"EXP_TYPE= 'NRC_IMAGE'", cards) and re.search(r"SUBARRAY= 'FULL ", cards):
                    return url
                break  # the exposures of a visit are mostly of one type
        return None
    return reserved(s3("stpubdata", "jwst/public/jw")[0], 2, exposure)


DATASETS = {
    "ooi-das": ooi_das,
    "eegmmidb": eegmmidb,
    "demand": demand,
    "dandi-000951": dandi_000951,
    "dandi-001174": dandi_001174,
    "smartspim": smartspim,
    "cell-painting": cell_painting,
    "openorganelle": openorganelle,
    "ds004044": openneuro_ds004044,
    "himawari": himawari,
    "landsat8": lambda: halves(hyperspectral("doi:10.34810/DATA1514"), 1),
    "hyperion": lambda: halves(hyperspectral("doi:10.34810/DATA1513"), 1),
    "jwst": jwst,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or DATASETS:
        print(json.dumps({name: DATASETS[name]()}, indent=1), flush=True)
