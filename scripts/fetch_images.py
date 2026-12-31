"""Download the excerpts of elevation, satellite and climate data that scripts/image_compression.py measures.

The excerpts are read from NASADEM, Harmonized Landsat Sentinel-2 (HLS), Sentinel-1 GRD and MODIS 13Q1 on the Microsoft
Planetary Computer, Sentinel-2 L2A and GOES-16 on AWS, OISST v2.1 at NOAA and ERA5 on Google Cloud. All are public and
need no account. Each is saved as an int16 .npy file of shape (images, rows, columns). The values of Sentinel-1 and
Sentinel-2 are uint16 below 32,768 and are saved as the same int16 values.

Usage: pip install -e ".[images]"
       python scripts/fetch_images.py [dem hls sentinel2 sentinel1 modis goes oisst era5]

The files go to images/ in the data directory (data/, or ELC_DATA), about 520 MB. results/image_excerpts.json lists the
source, shape and SHA-256 of each. An excerpt that differs from its SHA-256 there is reported, because its archive has
changed since the measurements.
"""
import argparse
import datetime
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import netCDF4
import numpy as np
import rasterio
import requests
from rasterio.windows import Window

from elc import manifest
from elc.extract import sha256

LIST = Path(__file__).resolve().parents[1] / "results" / "image_excerpts.json"
PLANETARY = "https://planetarycomputer.microsoft.com/api"
SENTINEL2 = ("https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/15/T/VG/2023/9/"
             "S2A_15TVG_20230903_0_L2A/")
GOES = "https://noaa-goes16.s3.amazonaws.com/"
OISST = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
         "{:%Y%m}/oisst-avhrr-v02r01.{:%Y%m%d}.nc")
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/raw/"
IOWA = [-93.6, 42, -93.5, 42.1]


def request(url, tries=5, **kwargs):
    for k in range(tries):
        try:
            r = requests.request("POST" if "json" in kwargs else "GET", url, timeout=180, **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def in_parallel(function, items, workers=12):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


def item(collection, name):
    return request(f"{PLANETARY}/stac/v1/collections/{collection}/items/{name}").json()


def search(collection, first, last, tile, **query):
    """The items of a collection over Iowa between two dates whose names have the tile, sorted by name."""
    found = request(f"{PLANETARY}/stac/v1/search", json=dict(
        collections=[collection], bbox=IOWA, limit=200, datetime=f"{first}/{last}", **query)).json()["features"]
    return [f for f in found if tile in f["id"]]


def window(url, column, row, width, height):
    with rasterio.open(url) as d:
        return d.read(1, window=Window(column, row, width, height))


def asset(found, name, *where):
    """A window of one file of an item of the Planetary Computer, whose links need a signature."""
    link = request(f"{PLANETARY}/sas/v1/sign", params={"href": found["assets"][name]["href"]}).json()["href"]
    return window(link, *where)


def hdf5(url, variable):
    with h5py.File(io.BytesIO(request(url).content), "r") as f:
        return f[variable][...]


def dem():
    for name, tile in (("dem-alps", "NASADEM_HGT_n45e007"), ("dem-iowa", "NASADEM_HGT_n42w094")):
        yield name, asset(item("nasadem", tile), "elevation", 512, 512, 2048, 2048)[None], tile


def hls():
    sentinel = {"platform": {"in": ["sentinel-2a", "sentinel-2b"]}}
    found = {}
    for month in range(1, 13):
        for f in search("hls2-s30", f"2023-{month:02d}-01", f"2023-{month:02d}-28", ".T15TVG.", query=sentinel):
            found[f["id"]] = f
    dates = [found[k] for k in sorted(found)]
    series = np.stack(in_parallel(lambda f: asset(f, "B04", 1024, 1024, 512, 512), dates))
    yield "hls-red-time", series, f"HLS S30 v2.0, tile T15TVG, B04, {len(dates)} dates of 2023"
    clear = "HLS.S30.T15TVG.2023224T170859.v2.0"
    for band in ("B04", "B08", "B11"):
        yield f"hls-{band}", asset(found[clear], band, 512, 512, 2048, 2048)[None], f"{clear} {band}"


def sentinel2():
    for band in ("B04", "B08"):
        yield f"s2-{band}", window(f"{SENTINEL2}{band}.tif", 2048, 2048, 3072, 3072)[None], f"{SENTINEL2}{band}.tif"


def sentinel1():
    name = "S1D_IW_GRDH_1SDV_20261225T001306_20261225T001333_006054_00BB82"
    yield "s1-vv", asset(item("sentinel-1-grd", name), "vv", 8192, 8192, 2048, 2048)[None], f"{name} vv"


def modis():
    found = {}
    for year in range(2020, 2024):
        for f in search("modis-13Q1-061", f"{year}-01-01", f"{year}-12-31", ".h11v04."):
            found[f["id"]] = f
    dates = [found[k] for k in sorted(found, key=lambda k: k.split(".")[1])]
    ndvi = "250m_16_days_NDVI"
    series = np.stack(in_parallel(lambda f: asset(f, ndvi, 1024, 1024, 512, 512), dates))
    yield "modis-ndvi-time", series, f"MODIS 13Q1 v6.1, tile h11v04, NDVI, {len(dates)} dates of 2020 to 2023"
    one = "MYD13Q1.A2023185.h11v04.061.2023214063237"
    yield "modis-ndvi", asset(found[one], ndvi, 512, 512, 2048, 2048)[None], one


def goes():
    def keys(prefix):
        listing = request(GOES, params={"list-type": 2, "prefix": prefix}).text
        return re.findall("<Key>([^<]+)</Key>", listing)
    minutes = [k for hour in (17, 18, 19) for k in keys(f"ABI-L2-CMIPM/2024/170/{hour}/OR_ABI-L2-CMIPM1-M6C13")]
    series = np.stack(in_parallel(lambda k: hdf5(GOES + k, "CMI"), minutes))
    yield "goes-ir-time", series, f"GOES-16 CMIPM, mesoscale 1, band 13, 2024 day 170, 17 to 19 UTC, {len(minutes)} images"
    disk = keys("ABI-L2-CMIPF/2024/170/18/OR_ABI-L2-CMIPF-M6C13")[0]
    yield "goes-ir-disk", hdf5(GOES + disk, "CMI")[1808:3616, 1808:3616][None], disk
    blue = keys("ABI-L2-CMIPM/2024/170/18/OR_ABI-L2-CMIPM1-M6C01")[0]
    yield "goes-blue", hdf5(GOES + blue, "CMI")[None], blue


def oisst():
    days = [datetime.date(2023, 1, 1) + datetime.timedelta(i) for i in range(365)]
    images = in_parallel(lambda d: hdf5(OISST.format(d, d), "sst")[0, 0], days, workers=8)
    yield "sst-time", np.stack(images)[:, 232:488, 640:896], "OISST v2.1, 365 days of 2023, central Pacific"
    yield "sst", images[days.index(datetime.date(2023, 6, 15))][None], "OISST v2.1, 2023-06-15"


def era5():
    for name, path in (("era5-t2m", "date-variable-single_level/2020/01/01/2m_temperature/surface.nc"),
                       ("era5-u10", "date-variable-single_level/2020/01/01/10m_u_component_of_wind/surface.nc"),
                       ("era5-z500", "date-variable-pressure_level/2020/01/01/geopotential/500.nc")):
        with netCDF4.Dataset("era5", memory=request(ERA5 + path).content) as d:
            d.set_auto_maskandscale(False)
            yield name, next(v for v in d.variables.values() if v.ndim == 3)[:], path


SOURCES = dict(dem=dem, hls=hls, sentinel2=sentinel2, sentinel1=sentinel1, modis=modis, goes=goes, oisst=oisst, era5=era5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sources", nargs="*", help=f"sources to download (default: all): {' '.join(SOURCES)}")
    args = ap.parse_args(argv)
    directory = manifest.data_dir() / "images"
    directory.mkdir(parents=True, exist_ok=True)
    listed = json.loads(LIST.read_text()) if LIST.exists() else {}
    changed = []
    for source in args.sources or SOURCES:
        for name, x, origin in SOURCES[source]():
            if x.dtype.kind == "u" and x.max() >= 1 << 15:
                raise ValueError(f"{name}: a value of {x.max()} does not fit int16")
            x = np.ascontiguousarray(x, dtype="<i2")
            np.save(directory / f"{name}.npy", x)
            entry = dict(source=origin, shape=list(x.shape), sha256=sha256(x))
            if name in listed and listed[name]["sha256"] != entry["sha256"]:
                changed.append(name)
            listed.setdefault(name, entry)
            print(f"{name:16s} {x.shape} {'DIFFERS from the measured excerpt' if name in changed else ''}", flush=True)
    LIST.write_text(json.dumps(dict(sorted(listed.items())), indent=1) + "\n")
    if changed:
        sys.exit(f"differ from {LIST.name}: {' '.join(changed)}")


if __name__ == "__main__":
    main()
