"""Choose the recordings of heldout_datasets.toml from the public archives, and print them as TOML.

    python scripts/choose_heldout.py [recording ids ...]

Nothing is compressed, and the choice does not look at how well a recording compresses or at its quality. Each entry of
SOURCES is one lab and one kind of recording. Its candidates are put in the order of the SHA-256 of the seed and their
names, and the first eligible one is taken. A candidate is eligible if it is a 2D int16 series with at least 16 channels
and 240 s, from an animal that is not in datasets.toml. Where a file holds several eligible series, the same order picks
one. The three segments start at whole hundredths of the recording, drawn from 5 to 30, 40 to 60 and 70 to 95 with the
same seed and the id of the recording.

The archives grow, so a later run can print other recordings than heldout_datasets.toml, which is the list that counts.
"""
import hashlib
import json
import re
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import remfile
import requests

from elc import manifest

BENCHMARK = manifest.REPO / "datasets.toml"
SEED = "deltazig-heldout-1"
MIN_CHANNELS, MIN_SECONDS = 16, 240
EARLY = ((2, 6), (8, 12), (14, 18))
DANDI = "https://api.dandiarchive.org/api"
AIND = "https://aind-open-data.s3.amazonaws.com/"
ALLEN = "https://allen-brain-observatory.s3.amazonaws.com/"
HTTP = requests.Session()
HTTP.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))


def draw(name):
    return hashlib.sha256(f"{SEED}/{name}".encode()).digest()


def positions(recording, windows=((5, 30), (40, 60), (70, 95))):
    out = []
    for i, (first, last) in enumerate(windows):
        out.append((first + int.from_bytes(draw(f"{recording}/segment {i}")) % (last - first + 1)) / 100)
    return out


def get(url, **params):
    r = HTTP.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r


def s3(host, prefix, delimiter="/"):
    """The prefixes and keys below `prefix`."""
    prefixes, keys, token = [], [], {}
    while True:
        text = get(host, **{"list-type": 2, "prefix": prefix, "delimiter": delimiter}, **token).text
        prefixes += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", text)
        keys += [k.replace("&amp;", "&") for k in re.findall(r"<Key>([^<]+)</Key>", text)]
        more = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not more:
            return prefixes, keys
        token = {"continuation-token": more[1].replace("&amp;", "&")}


def dandi_assets(dandiset):
    url, out = f"{DANDI}/dandisets/{dandiset}/versions/draft/assets/?page_size=1000&glob=*.nwb", []
    while url:
        page = get(url).json()
        out += page["results"]
        url = page["next"]
    return out


def dandi(dandiset, name="", band="ap"):
    """The first eligible file whose path matches `name`, and one of its eligible series."""
    for asset in sorted((a for a in dandi_assets(dandiset) if re.search(name, a["path"])), key=lambda a: draw(a["path"])):
        with h5py.File(remfile.File(f"{DANDI}/assets/{asset['asset_id']}/download/"), "r") as f:
            found = {}
            for key, group in f["acquisition"].items():
                if not str(group.attrs.get("neurodata_type")).endswith("ElectricalSeries") or "data" not in group:
                    continue
                if "starting_time" in group:
                    rate = float(group["starting_time"].attrs["rate"])
                else:
                    rate = float(1 / np.median(np.diff(group["timestamps"][:2001])))
                d = group["data"]
                if (d.dtype == np.int16 and d.ndim == 2 and d.shape[1] >= MIN_CHANNELS
                        and d.shape[0] >= MIN_SECONDS * rate and (rate < 5000) == (band == "lf")):
                    found[key] = rate
            if found:
                key = min(found, key=draw)
                license = ";".join(dandi_license(dandiset)).replace("spdx:", "")
                return dict(source="dandi", dandiset=dandiset, asset=asset["asset_id"], path=asset["path"],
                            series=f"acquisition/{key}", rate=round(found[key], 2), license=license)
    raise ValueError(f"no eligible file in {dandiset}")


def dandi_license(dandiset):
    return get(f"{DANDI}/dandisets/{dandiset}/versions/draft/info/").json()["metadata"]["license"]


def ibl(lab, band="ap"):
    """A raw file of DANDI 000409 from a subject of this lab. The labs are the folders of IBL's public bucket."""
    subjects = s3("https://ibl-brain-wide-map-public.s3.amazonaws.com/", f"data/{lab}/Subjects/")[0]
    names = "|".join(re.escape(re.sub("[^A-Za-z0-9]", "-", p.split("/")[3])) for p in subjects)
    return dandi("000409", rf"^sub-({names})/.*desc-raw", band)


def aind(wanted, allowed=()):
    """A stream of a session whose probes all have the part number `wanted`, or one of `allowed` beside it.

    With `allowed`, the wanted probe is the one that has an AP band, because Neuropixels 2.0 probes have a single band.
    """
    used = set(re.findall(r'id = "aind-(\d+)', BENCHMARK.read_text()))
    sessions = [p for p in s3(AIND, "ecephys_")[0]
                if re.fullmatch(r"ecephys_\d{6}_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d/", p) and p[8:14] not in used]
    for session in sorted(sessions, key=draw):
        settings = [k for k in s3(AIND, session + "ecephys/ecephys_clipped/", "")[1] if k.endswith("settings.xml")]
        if not settings:
            continue
        parts = set(re.findall(r'probe_part_number="([^"]+)"', get(AIND + urllib.parse.quote(settings[0])).text))
        if wanted not in parts or parts - {wanted, *allowed}:
            continue
        streams = [p for p in s3(AIND, session + "ecephys/ecephys_compressed/")[0]
                   if "Neuropix-PXI" in p and "LFP" not in p and (not allowed or "-AP.zarr" in p)]
        for stream in sorted(streams, key=draw):
            url = AIND + urllib.parse.quote(stream) + "traces_seg0"
            array = get(url + "/.zarray").json()
            if array["dtype"] == "<i2" and array["shape"][0] >= MIN_SECONDS * 30000:
                license = get(AIND + session + "data_description.json").json()["license"]
                return dict(source="zarr", url=url, rate=30000.0, license=license)
    raise ValueError(f"no eligible session with {wanted}")


def allen(folder, pattern, rate):
    """A probe of a session that is not in datasets.toml."""
    used = BENCHMARK.read_text()
    sessions = [p for p in s3(ALLEN, folder)[0] if re.search(r"/\d+/$", p) and p.split("/")[-2] not in used]
    for session in sorted(sessions, key=draw):
        files = [k for k in s3(ALLEN, session, "")[1] if re.search(pattern, k)]
        if files:
            return dict(source="s3", url=ALLEN + min(files, key=draw), channels=384, rate=rate,
                        license="Allen Institute Terms of Use")
    raise ValueError(f"no eligible session in {folder}")


def zenodo(record, file, member=None, rate=30000.0):
    url = f"https://zenodo.org/api/records/{record}/files/{file}/content"
    out = dict(source="zip" if member else "s3", url=url, channels=384, rate=rate, license="CC-BY-4.0")
    return {**out, "member": member} if member else out


NP1_RESCALED = dict(raw=False, group="Neuropixels 1.0 AP band, rescaled")
NP2_RESCALED = dict(raw=False, group="Neuropixels 2.0, rescaled")
LF_RESCALED = dict(raw=False, group="Neuropixels LF band, rescaled")
IBL_LABS = ["angelakilab", "danlab", "hausserlab", "mainenlab", "wittenlab"]  # the IBL labs without a recording so far
WIDEBAND = {  # labs without a recording so far
    "rodgers": ("000231", r"ecephys", "Cambridge NeuroTech H3 (Open Ephys)", "Rodgers"),
    "peyrache": ("000939", "", "Cambridge NeuroTech H5", "Peyrache"),
    "nolan": ("000943", "", "tetrodes", "Nolan"),
    "chestek": ("000953", "", "Utah array (Blackrock)", "Chestek"),
    "nelson": ("001177", "", "not stated", "Nelson"),
    "schneider": ("001259", "", "Masmanidis 128AxN silicon probe", "Schneider"),
    "yang": ("001640", "", "tetrodes", "Yang"),
    "dudchenko": ("001699", "", "silicon probe, 2 x 32 channels (Intan)", "Wood and Dudchenko"),
    "lin": ("001955", "", "not stated (Open Ephys)", "Leibniz Institute for Neurobiology"),
}
ZIP_2024 = "2024-08-18_19-19-06/Record Node 103/experiment1/recording1/continuous/Neuropix-PXI-100.ProbeA-AP/continuous.dat"
ZIP_2019 = "2019-07-18_13-16-40/experiment1/recording1/continuous/Neuropix-PXI-100.0/continuous.dat"


def sources():
    """id: (how to choose, band, probe, lab, other fields)"""
    out = {}
    for lab in IBL_LABS:
        name = lab.removesuffix("lab")
        out[f"ibl-{name}-ap"] = lambda lab=lab: ibl(lab), "ap", "Neuropixels 1.0", f"IBL, {name.title()}", {}
    out["petersen-np1-ap"] = lambda: dandi("001530", r"raw\.nwb$"), "ap", "Neuropixels 1.0", "Petersen", {}
    out["carlen-np1-ap"] = lambda: dandi("001260", "desc-raw"), "ap", "Neuropixels 1.0", "Carlén", {}
    out["jazayeri-ppc-ap"] = lambda: dandi("001275", "ecephys"), "ap", "Neuropixels 1.0", "Jazayeri", {}
    for mouse in ("JC131", "JC164", "MM029"):
        out[f"churchland-{mouse.lower()}-np2-ap"] = (lambda mouse=mouse: dandi("002178", f"^sub-{mouse}/.*desc-raw"), "ap",
                                                     "Neuropixels 2.0", "Churchland (UCLA)", {})
    institute = "Allen Institute for Neural Dynamics"
    out["aind-held-np1-ap"] = lambda: aind("PRB_1_4_0480_1"), "ap", "Neuropixels 1.0", institute, NP1_RESCALED
    out["aind-held-np1400-ap"] = (lambda: aind("NP1400", ("NP2020", "NP2021")), "ap", "Neuropixels Opto (NP1400)",
                                  institute, NP1_RESCALED)
    out["allen-held-vbn-ap"] = (lambda: allen("visual-behavior-neuropixels/raw-data/", r"/spike_band\.dat$", 30000.0), "ap",
                                "Neuropixels 1.0", "Allen Institute", NP1_RESCALED)
    out["allen-held-dg-ap"] = (lambda: allen("dynamic-gating/raw-data/", r"/ap_band\.dat$", 30000.0), "ap",
                               "Neuropixels 1.0", "Allen Institute", NP1_RESCALED)
    out["kremkow-np1-ap"] = (lambda: zenodo(6850116, "2019-07-18_13-16-40.zip", ZIP_2019), "ap", "Neuropixels 1.0",
                             "Kremkow", NP1_RESCALED)
    out["amsterdam-np1-ap"] = (lambda: zenodo(15577658, "Electrophysiology.zip", ZIP_2024), "ap",
                               "Neuropixels 1.0 (PRB_1_4_0480_1_C)", "University of Amsterdam", NP1_RESCALED)
    out["emanuel-np1-ap"] = lambda: dandi("001788"), "ap", "Neuropixels 1.0", "Emanuel", NP1_RESCALED
    for part, kind in [("NP2010", "four-shank"), ("NP2014", "four-shank"), ("NP2021", "Quad Base")]:
        out[f"aind-held-{part.lower()}"] = (lambda part=part: aind(part), "ap", f"Neuropixels 2.0 {kind} ({part})", institute,
                                            NP2_RESCALED)
    out["shen-np2"] = lambda: dandi("001428"), "ap", "Neuropixels 2.0", "Shen", NP2_RESCALED
    with_lf = sorted(IBL_LABS, key=lambda lab: draw(f"lf/{lab}"))[:2]
    for lab in with_lf:
        name = lab.removesuffix("lab")
        out[f"ibl-{name}-lf"] = lambda lab=lab: ibl(lab, "lf"), "lf", "Neuropixels 1.0", f"IBL, {name.title()}", {}
    out["petersen-np1-lf"] = lambda: dandi("001530", r"raw\.nwb$", "lf"), "lf", "Neuropixels 1.0", "Petersen", {}
    out["allen-held-vbn-lf"] = (lambda: allen("visual-behavior-neuropixels/raw-data/", r"/lfp_band\.dat$", 2500.0), "lf",
                                "Neuropixels 1.0", "Allen Institute", LF_RESCALED)
    out["kremkow-v1-lf"] = (lambda: zenodo(13858180, min(["continuous.dat", "continuous_tang.dat"], key=draw), rate=2500.0),
                            "lf", "Neuropixels 1.0", "Kremkow", LF_RESCALED)
    for lab in sorted(WIDEBAND, key=draw)[:5]:
        dandiset, name, probe, label = WIDEBAND[lab]
        out[f"{lab}-wideband"] = (lambda d=dandiset, n=name: dandi(d, n), "wideband", probe, label, {})
    out["tye-wideband"] = (lambda: dandi("001749"), "wideband", "not stated", "Tye", dict(raw=False))
    return out


def choose(name):
    how, band, probe, lab, other = SOURCES[name]
    drawn = positions(name, EARLY) if name == "amsterdam-np1-ap" else positions(name)
    return dict(id=name, **how(), band=band, probe=probe, lab=lab, **other, positions=drawn)


def main():
    wanted = sys.argv[1:] or list(SOURCES)
    with ThreadPoolExecutor(8) as pool:
        for entry in pool.map(choose, wanted):
            print("[[recording]]")
            for key, value in entry.items():
                print(f"{key} = {json.dumps(value, ensure_ascii=False)}")
            print(flush=True)


SOURCES = sources()

if __name__ == "__main__":
    main()
