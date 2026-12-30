"""Where the scripts of this directory find the segments of `python -m elc.extract` and put what they build and write."""
import sys
from pathlib import Path

from elc import manifest

SEGMENTS = manifest.data_dir() / "segments"
BUILD = Path(__file__).resolve().parent / "build"      # the libraries that build.sh writes
OUT = BUILD / "out"                                    # what the scripts write
OUT.mkdir(parents=True, exist_ok=True)
EXT = "dylib" if sys.platform == "darwin" else "so"
