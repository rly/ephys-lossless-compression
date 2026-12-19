"""Extract 10 s AP-band segments at 20%, 50% and 80% of the two IBL raw NWB files of DANDI 000409 to .npy files.

Usage: python extract.py NWB_DIR OUT_DIR
"""
import sys
from pathlib import Path

import h5py
import numpy as np

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEG = 300_000  # 10 s at 30 kHz

files = {
    "CSHL047": DATA / "sub-CSHL047_ses-2d5f6d81-38c4-4bdc-ac3c-302ea4d5f46e_desc-raw_ecephys.nwb",
    "ZAD025": DATA / "sub-CSH-ZAD-025_ses-c557324b-b95d-414c-888f-6ee1329a2329_desc-raw_ecephys.nwb",
}
for sess, f in files.items():
    with h5py.File(f, "r") as h:
        for probe in ("Probe00AP", "Probe01AP"):
            d = h[f"acquisition/ElectricalSeries{probe}/data"]
            n = d.shape[0]
            for frac in (0.2, 0.5, 0.8):
                # align to the source chunk grid
                start = int(n * frac) // 13020 * 13020
                x = d[start:start + SEG]
                name = f"{sess}_{probe}_{int(frac * 100)}"
                np.save(OUT / f"{name}.npy", x)
                print(name, x.shape, x.min(), x.max(), flush=True)
