"""Builds of the deltazig C library, loaded side by side in one process and called with ctypes.

`elc.deltazig_c` wraps one build at a time, for the results in results/raw. The classes here load any build of the
repository's main branch since commit 3bea207, whose encoding options have the difference axis and the Haar axes, or of
its pull request 13, which adds value maps, a predictor and checksums.
"""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

CODES = {np.dtype("uint16"): 0x01, np.dtype("int16"): 0x11}
TRIAL = -1  # of the mode, the split, the value map and the predictor: the encoder chooses for each chunk
OFF = 0
ON = 1  # of the predictor: mode 2 in every tile
FIND = 65535  # slot_first: the encoder finds it


class Options(ctypes.Structure):
    """dz_encode_options with the fields of pull request 13. Builds of the main branch before it read the first seven."""
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("checksum", ctypes.c_int), ("split", ctypes.c_int), ("delta_axis", ctypes.c_uint8),
                ("haar_axes", ctypes.c_uint32), ("value_map", ctypes.c_int), ("predictor", ctypes.c_int),
                ("slot_period", ctypes.c_uint16), ("slot_width", ctypes.c_uint16), ("slot_first", ctypes.c_uint16)]


def commit(path):
    """The commit of the repository that holds the library, with "-dirty" if its C sources differ from it."""
    c_dir = Path(path).resolve().parent.parent
    try:
        head = subprocess.run(["git", "-C", str(c_dir), "rev-parse", "--short", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(c_dir), "status", "--porcelain", "--", "src", "include"],
                               check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


class Library:
    """One build with one set of options, which are its defaults except for the predictor and the checksum."""

    def __init__(self, path, predictor=TRIAL, checksum=OFF):
        self.lib = ctypes.CDLL(str(Path(path).resolve()))
        self.lib.dz_context_create.restype = ctypes.c_void_p
        self.lib.dz_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        self.lib.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_void_p]
        self.lib.ZSTD_versionString.restype = ctypes.c_char_p
        self.context = ctypes.c_void_p(self.lib.dz_context_create())
        self.options = Options(0, TRIAL, 1, checksum, TRIAL, 0, 0, TRIAL, predictor, 0, 0, FIND)
        self.commit = commit(path)
        self.libzstd = self.lib.ZSTD_versionString().decode()

    def encode(self, x, out=None):
        """The chunk of a C-contiguous array, as a view of `out`, which has at least 2 * x.nbytes + 65,536 bytes."""
        if out is None:
            out = np.empty(2 * x.nbytes + (1 << 16), np.uint8)
        size = ctypes.c_size_t()
        shape = (ctypes.c_uint64 * x.ndim)(*x.shape)
        status = self.lib.dz_encode(self.context, x.ctypes.data, CODES[x.dtype], x.ndim, shape,
                                    ctypes.byref(self.options), out.ctypes.data, out.nbytes, ctypes.byref(size))
        if status != 0:
            raise RuntimeError(f"dz_encode returned {status}")
        return out[:size.value]

    def decode(self, chunk, out):
        status = self.lib.dz_decode(self.context, chunk.ctypes.data, chunk.nbytes, out.ctypes.data, out.nbytes, None)
        if status != 0:
            raise RuntimeError(f"dz_decode returned {status}")
        return out
