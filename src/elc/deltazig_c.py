"""The deltazig format (version 0.1, a draft) through its C library, called with ctypes.

The library is built from https://github.com/NeurodataWithoutBorders/deltazig with `make -C c`, and is found at
DELTAZIG_LIBRARY or, by default, at ../deltazig/c/build/ next to this repository. Column groups of fewer than all
channels need a build of the repository's column-groups branch, which also provides dz_decode_region. Value maps and
prediction need a build of its pull request 13. What a library supports is found from the header of a small chunk that
it encodes.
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
SPLIT_NONE = 0
SPLIT_TRIAL = -1
VALUE_MAP_AUTO = -1
PREDICTOR_OFF = 0
PREDICTOR_ON = 1
PREDICTOR_TRIAL = -1
SLOT_FIRST_FIND = 65535


class _Options(ctypes.Structure):
    """dz_encode_options of pull request 13. Other builds of the main branch read only the first fields, which are the
    same."""
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("checksum", ctypes.c_int), ("split", ctypes.c_int), ("delta_axis", ctypes.c_uint8),
                ("haar_axes", ctypes.c_uint32), ("value_map", ctypes.c_int), ("predictor", ctypes.c_int),
                ("slot_period", ctypes.c_uint16), ("slot_width", ctypes.c_uint16), ("slot_first", ctypes.c_uint16)]


def _options(block_rows, mode, level, split, delta_axis=0, predictor=PREDICTOR_OFF):
    return _Options(block_rows, mode, level, 0, split, delta_axis, 0, VALUE_MAP_AUTO, predictor, 0, 0, SLOT_FIRST_FIND)


class _GroupOptions(ctypes.Structure):
    """dz_encode_options of the column-groups branch, which has the split of each tile and column groups."""
    _fields_ = [("block_rows", ctypes.c_uint32), ("mode", ctypes.c_int), ("zstd_level", ctypes.c_int),
                ("zstd_checksum", ctypes.c_int), ("split", ctypes.c_int), ("group_columns", ctypes.c_uint32)]


_library = None
_context = None
_has_delta_axis = False
_has_predictor = False


def library_path():
    return Path(os.environ.get("DELTAZIG_LIBRARY", DEFAULT_LIBRARY))


def _probe(lib, context):
    """Whether the library reads the options for the difference axis and for the predictor, from bytes 8 and 10 of the
    header (SPEC.md, section 6.1), which are 0 in the chunks of a library without them."""
    x = np.arange(64 * 64, dtype=np.int16).reshape(64, 64)
    shape = (ctypes.c_uint64 * 2)(*x.shape)
    out = ctypes.create_string_buffer(4 * x.nbytes + 65536)
    size = ctypes.c_size_t()
    options = _options(0, MODE_TRIAL, 1, SPLIT_TRIAL, delta_axis=1, predictor=PREDICTOR_ON)
    status = lib.dz_encode(context, x.ctypes.data, DTYPE_CODES[x.dtype], 2, shape, ctypes.byref(options), out, len(out),
                           ctypes.byref(size))
    if status != 0:
        raise RuntimeError(f"dz_encode of a test chunk: {lib.dz_status_string(status).decode()}")
    return out.raw[8] == 1, out.raw[10] == 1


def _load():
    global _library, _context, _has_delta_axis, _has_predictor
    if _library is None:
        path = library_path()
        if not path.exists():
            raise FileNotFoundError(f"the deltazig C library is not at {path}; build it with `make -C c` in a clone "
                                    "of https://github.com/NeurodataWithoutBorders/deltazig, or set DELTAZIG_LIBRARY")
        lib = ctypes.CDLL(str(path))
        options = _GroupOptions if hasattr(lib, "dz_decode_region") else _Options
        lib.dz_context_create.restype = ctypes.c_void_p
        lib.dz_encoded_size_bound.restype = ctypes.c_size_t
        lib.dz_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(options), ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        lib.dz_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_void_p]
        if hasattr(lib, "dz_decode_region"):
            lib.dz_encoded_size_bound_groups.restype = ctypes.c_size_t
            lib.dz_encoded_size_bound_groups.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64),
                                                         ctypes.c_uint32, ctypes.c_uint32]
            lib.dz_decode_region.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64,
                                             ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
                                             ctypes.c_size_t, ctypes.c_void_p]
        lib.dz_recommended_block_rows.restype = ctypes.c_uint32
        lib.dz_status_string.restype = ctypes.c_char_p
        lib.ZSTD_versionString.restype = ctypes.c_char_p
        _context = lib.dz_context_create()
        if not _context:
            raise MemoryError("dz_context_create failed")
        lib.dz_decode.restype = lib.dz_encode.restype = ctypes.c_int
        if options is _Options:
            _has_delta_axis, _has_predictor = _probe(lib, _context)
        axis = [ctypes.c_uint8] if _has_delta_axis else []
        array = [ctypes.c_uint8, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64)]
        lib.dz_encoded_size_bound.argtypes = [*array, *axis, ctypes.c_uint32]
        lib.dz_recommended_block_rows.argtypes = [*array, *axis]
        _library = lib
    return _library


SOURCES = ["src", "include", "third_party", "Makefile"]  # the files of the library's directory c/ that its build reads


def _git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def versions():
    """The commit of the deltazig repository that the library was built from, and the version of libzstd.

    The library is taken to be built from the checked-out commit of the repository that holds it (in c/build/). A
    library that is older than any of its source files was built from other sources, so it is refused with an error.
    If the sources differ from the commit, the commit is recorded with the suffix "-dirty". The commit is None if
    the library is not in a git repository."""
    lib = _load()
    path = library_path().resolve()
    c_dir = path.parent.parent
    try:
        commit = _git(c_dir, "rev-parse", "--short", "HEAD")
        dirty = _git(c_dir, "status", "--porcelain", "--", *SOURCES)
    except (OSError, subprocess.CalledProcessError):
        commit = None
    else:
        built = path.stat().st_mtime
        newer = [str(f.relative_to(c_dir)) for name in SOURCES for f in [c_dir / name, *(c_dir / name).rglob("*")]
                 if f.is_file() and f.stat().st_mtime > built]
        if newer:
            raise RuntimeError(f"the deltazig library at {path} is older than {', '.join(newer)}; rebuild it with "
                               f"`make -C {c_dir}`")
        if dirty:
            commit += "-dirty"
    return dict(deltazig_commit=commit, libzstd=lib.ZSTD_versionString().decode())


def recommended_block_rows(shape, dtype):
    """B as section 8 of the specification recommends for a chunk of this shape and type, with one column group."""
    lib = _load()
    dims = (ctypes.c_uint64 * len(shape))(*shape)
    axis = [0] if _has_delta_axis else []
    return int(lib.dz_recommended_block_rows(DTYPE_CODES[np.dtype(dtype)], len(shape), dims, *axis))


def supports_column_groups():
    """Whether the library encodes column groups of fewer than all channels and decodes regions of a chunk."""
    return hasattr(_load(), "dz_decode_region")


def supports_prediction():
    """Whether the library has the value maps and the predictor of pull request 13."""
    _load()
    return _has_predictor


def encode(x, mode=MODE_TRIAL, block_rows=0, level=1, group_columns=0, split=SPLIT_TRIAL,
           predictor=PREDICTOR_OFF):
    """Encodes a chunk. group_columns 0 means one column group of all channels. group_columns other than 0 needs a
    library of the column-groups branch. predictor other than PREDICTOR_OFF needs a library of pull request 13, which
    chooses a value map with every predictor option."""
    lib = _load()
    if predictor != PREDICTOR_OFF and not supports_prediction():
        raise RuntimeError(f"the library at {library_path()} does not support prediction; build pull request 13 of the "
                           "deltazig repository and set DELTAZIG_LIBRARY")
    x = np.ascontiguousarray(x)
    shape = (ctypes.c_uint64 * x.ndim)(*x.shape)
    code = DTYPE_CODES[x.dtype]
    if group_columns:
        if not supports_column_groups():
            raise RuntimeError(f"the library at {library_path()} does not support column groups; build the "
                               "column-groups branch and set DELTAZIG_LIBRARY")
        bound = lib.dz_encoded_size_bound_groups(code, x.ndim, shape, block_rows, group_columns)
    else:
        axis = [0] if _has_delta_axis else []
        bound = lib.dz_encoded_size_bound(code, x.ndim, shape, *axis, block_rows)
    out = ctypes.create_string_buffer(bound)
    size = ctypes.c_size_t()
    if supports_column_groups():
        options = _GroupOptions(block_rows, mode, level, 0, split, group_columns)
    else:
        options = _options(block_rows, mode, level, split, predictor=predictor)
    status = lib.dz_encode(_context, x.ctypes.data, code, x.ndim, shape, ctypes.byref(options), out, bound,
                           ctypes.byref(size))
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


def decode_region(b, rows, columns, dtype):
    """Decodes rows[0]:rows[1] and columns[0]:columns[1] of a two-dimensional chunk, and only the tiles that hold them."""
    lib = _load()
    out = np.empty((rows[1] - rows[0], columns[1] - columns[0]), dtype=dtype)
    status = lib.dz_decode_region(_context, b, len(b), rows[0], out.shape[0], columns[0], out.shape[1],
                                  out.ctypes.data, out.nbytes, None)
    if status != 0:
        raise ValueError(f"dz_decode_region: {lib.dz_status_string(status).decode()}")
    return out
