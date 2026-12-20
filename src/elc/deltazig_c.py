"""The deltazig format (version 0.1, a draft) through its C library, called with ctypes.

The library is built from https://github.com/NeurodataWithoutBorders/deltazig with `make -C c`, and is found at
DELTAZIG_LIBRARY or, by default, at ../deltazig/c/build/ next to this repository.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = REPO.parent / "deltazig" / "c" / "build" / (
    "libdeltazig.dylib" if sys.platform == "darwin" else "libdeltazig.so")

DTYPE_CODES = {np.dtype("<u1"): 0x00, np.dtype("<u2"): 0x01, np.dtype("<u4"): 0x02, np.dtype("<u8"): 0x03,
               np.dtype("<i1"): 0x10, np.dtype("<i2"): 0x11, np.dtype("<i4"): 0x12, np.dtype("<i8"): 0x13}
MODE_TRIAL = -1


class _Options(ctypes.Structure):
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("zstd_checksum", ctypes.c_int)]


_library = None
_context = None


def library_path():
    return Path(os.environ.get("DELTAZIG_LIBRARY", DEFAULT_LIBRARY))


def _load():
    global _library, _context
    if _library is None:
        path = library_path()
        if not path.exists():
            raise FileNotFoundError(f"the deltazig C library is not at {path}; build it with `make -C c` in a clone "
                                    "of https://github.com/NeurodataWithoutBorders/deltazig, or set DELTAZIG_LIBRARY")
        lib = ctypes.CDLL(str(path))
        lib.dz_context_create.restype = ctypes.c_void_p
        lib.dz_encoded_size_bound.restype = ctypes.c_size_t
        lib.dz_encoded_size_bound.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64),
                                              ctypes.c_uint32]
        lib.dz_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(_Options), ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        lib.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_void_p]
        lib.dz_status_string.restype = ctypes.c_char_p
        lib.ZSTD_versionString.restype = ctypes.c_char_p
        _context = lib.dz_context_create()
        if not _context:
            raise MemoryError("dz_context_create failed")
        _library = lib
    return _library


def versions():
    """The commit of the deltazig repository that the library was built from, and the version of libzstd."""
    lib = _load()
    try:
        commit = subprocess.run(["git", "-C", str(library_path().parent), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(deltazig_commit=commit, libzstd=lib.ZSTD_versionString().decode())


def encode(x, mode=MODE_TRIAL, block_rows=0, level=1):
    lib = _load()
    x = np.ascontiguousarray(x)
    shape = (ctypes.c_uint64 * x.ndim)(*x.shape)
    code = DTYPE_CODES[x.dtype]
    bound = lib.dz_encoded_size_bound(code, x.ndim, shape, block_rows)
    out = ctypes.create_string_buffer(bound)
    size = ctypes.c_size_t()
    status = lib.dz_encode(_context, x.ctypes.data, code, x.ndim, shape, ctypes.byref(_Options(block_rows, mode, level, 0)),
                           out, bound, ctypes.byref(size))
    if status != 0:
        raise ValueError(f"dz_encode: {lib.dz_status_string(status).decode()}")
    return out.raw[:size.value]


def decode(b, shape, dtype):
    lib = _load()
    out = np.empty(shape, dtype=dtype)
    status = lib.dz_decode(_context, b, len(b), out.ctypes.data, out.nbytes, None)
    if status != 0:
        raise ValueError(f"dz_decode: {lib.dz_status_string(status).decode()}")
    return out
