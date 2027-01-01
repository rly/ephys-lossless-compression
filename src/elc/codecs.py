"""The codecs compared in the benchmark.

Every codec compresses one chunk, an int16 array of shape (samples, channels) holding one second of every channel,
and must reproduce it exactly. mtscomp is the exception: it writes a whole segment as one file of one-second chunks,
which is how it is used, so it is run on segments.

Blosc2 configurations are encoded and decoded with the blosc2-deltazig chunk library, which calls c-blosc2 the way the
HDF5-Blosc2 filter does (B2ND frames with an explicit block shape), single-threaded.
"""
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mtscomp
import muxpred
import numpy as np
from numcodecs.pcodec import PCodec
from wavpack_numcodecs.wavpack import WavPack

import blosc2_deltazig as bd

from . import deltazig_c


@dataclass
class Codec:
    name: str
    family: str
    description: str
    encode: Callable | None = None          # (chunk) -> bytes
    decode: Callable | None = None          # (bytes, shape, dtype) -> array
    run_segment: Callable | None = None     # (segment, rate) -> (nbytes, encode_s, decode_s, decoded)
    applies: Callable = field(default=lambda rec, chunk_shape: True)
    available: Callable = field(default=lambda: True)  # () -> whether the installed libraries can run the codec
    params: dict = field(default_factory=dict)


# --- zlib (the HDF5 deflate filter)

def gzip_codec(level):
    return Codec(
        name=f"gzip-{level}", family="HDF5 built-in",
        description=f"zlib level {level} on the chunk in time-major order, as the HDF5 deflate filter stores it",
        encode=lambda x: zlib.compress(x.tobytes(), level),
        decode=lambda b, shape, dtype: np.frombuffer(zlib.decompress(b), dtype=dtype).reshape(shape),
        params=dict(level=level))


# --- Blosc2 through the HDF5-Blosc2 filter's code path

def _b2_decode(b, shape, dtype):
    return bd.decode_chunk(b, shape, dtype)


def blosc2_codec(name, description, filters, clevel, blocks, codec=bd.Codec.ZSTD, filters_meta=None, family="Blosc2"):
    """blocks is a function of the chunk shape (None for the filter's default)."""
    def enc(x):
        bs = blocks(x.shape) if blocks else bd.default_blocks(x.shape, x.dtype, codec, clevel)
        return bd.encode_chunk(x, bs, filters=filters, filters_meta=filters_meta, codec=codec, clevel=clevel)
    return Codec(name=name, family=family, description=description, encode=enc, decode=_b2_decode,
                 params=dict(filters=list(filters), clevel=clevel, codec=codec,
                             filters_meta=list(filters_meta) if filters_meta else None))


F = bd.Filter


# --- the deltazig format through its C library

MODES = {"trial": ("trial", deltazig_c.MODE_TRIAL,
                   "with or without a Haar transform across channels as chosen by a trial of both on the first tile "
                   "of each chunk"),
         "mode0": ("time difference alone (mode 0)", 0, "with the time difference alone (mode 0) in every tile"),
         "mode1": ("Haar transform (mode 1)", 1, "with the Haar transform across channels (mode 1) in every tile")}


SPLITS = {"trial": (deltazig_c.SPLIT_TRIAL,
                    "the low bits of each value stored apart as the specification's rule chooses for each tile, if a "
                    "trial on the first tile of each chunk shows that this does not lengthen it"),
          "none": (deltazig_c.SPLIT_NONE, "no low bits stored apart")}


def deltazig_format_codec(mode="trial", split="trial"):
    """The format with one column group, as version 0.1 requires, through a library of the main branch."""
    label, code, text = MODES[mode]
    split_code, split_text = SPLITS[split]
    name = "deltazig-v0.1" if mode == "trial" else f"deltazig-v0.1-{mode}"
    name += "" if split == "trial" else "-nosplit"
    return Codec(name=name, family="deltazig",
                 description=f"the deltazig format, version 0.1 (a draft), through its C library, in tiles of up to "
                             f"2000 samples x all channels as its specification recommends, {text}, {split_text}, "
                             f"and zstd level 1 on each byte plane",
                 encode=lambda x: deltazig_c.encode(x, mode=code, split=split_code), decode=deltazig_c.decode,
                 available=lambda: not deltazig_c.supports_column_groups() and not deltazig_c.supports_prediction(),
                 params=dict(mode=mode, split=split, zstd_level=1, group_columns="all"))


def deltazig_pr13_codec(prediction=False):
    """The format with the additions of pull request 13 of the deltazig repository, with its encoder's defaults, or with
    the prediction that a writer turns on."""
    text = ("the deltazig format with the changes proposed in pull request 13 of its repository, which is open and may "
            "change, through the C library at commit 6cd01a3, ")
    if prediction:
        text += ("with prediction turned on: each value is predicted from nearby channels and earlier samples (mode 2), "
                 "and value maps close the gaps between the values that a channel uses, each where the encoder's trials "
                 "show a gain, and otherwise as deltazig-v0.1")
    else:
        text += ("with its default options: value maps close the gaps between the values that a channel uses, in chunks "
                 "that they make at least 10% shorter in the encoder's trial, and otherwise as deltazig-v0.1")
    predictor = deltazig_c.PREDICTOR_TRIAL if prediction else deltazig_c.PREDICTOR_OFF
    return Codec(name="deltazig-pr13-prediction" if prediction else "deltazig-pr13", family="deltazig", description=text,
                 encode=lambda x: deltazig_c.encode(x, predictor=predictor), decode=deltazig_c.decode,
                 available=deltazig_c.supports_prediction,
                 params=dict(mode="trial", split="trial", value_map="auto", predictor="trial" if prediction else "off",
                             zstd_level=1, group_columns="all"))


def deltazig_groups_codec(k):
    """The format with column groups of k channels, a proposed extension of version 0.1, which needs a build of the
    deltazig repository's column-groups branch."""
    return Codec(name=f"deltazig-groups-{k}ch", family="deltazig",
                 description=f"the deltazig format with column groups of {k} channel{'s' if k > 1 else ''}, a proposed "
                             f"extension of version 0.1, through the C library of the specification's column-groups "
                             f"branch, in tiles of the length that the branch recommends for {k} columns, with the "
                             f"mode chosen by a trial on the first tile of each chunk, and zstd level 1 (the measured commit, "
                             f"54380af, has no split; later commits of the branch also choose the split by a trial)",
                 encode=lambda x: deltazig_c.encode(x, group_columns=min(k, x.shape[1])), decode=deltazig_c.decode,
                 available=deltazig_c.supports_column_groups,
                 params=dict(mode="trial", split="trial", zstd_level=1, group_columns=k))


# --- numcodecs-style codecs

def pcodec_codec(level, channel_major):
    c = PCodec(level=level)
    if channel_major:
        def enc(x):
            return c.encode(np.ascontiguousarray(x.T))

        def dec(b, shape, dtype):
            return np.ascontiguousarray(np.frombuffer(c.decode(b), dtype=dtype).reshape(shape[::-1]).T)
    else:
        def enc(x):
            return c.encode(x)

        def dec(b, shape, dtype):
            return np.frombuffer(c.decode(b), dtype=dtype).reshape(shape)
    order = "channel-major (transposed before encoding and after decoding)" if channel_major else "time-major"
    return Codec(name=f"pcodec-{level}-{'cm' if channel_major else 'tm'}", family="pcodec",
                 description=f"pcodec level {level}, chunk flattened in {order} order", encode=enc, decode=dec,
                 params=dict(level=level, channel_major=channel_major))


def wavpack_codec(level):
    c = WavPack(level=level, bps=None, num_encoding_threads=1, num_decoding_threads=1)
    return Codec(name=f"wavpack-{level}", family="audio",
                 description=f"WavPack level {level}, lossless, through wavpack-numcodecs as the Allen Institute uses it",
                 encode=lambda x: c.encode(x),
                 decode=lambda b, shape, dtype: np.frombuffer(c.decode(b), dtype=dtype).reshape(shape),
                 params=dict(level=level))


def mtscomp_segment(x, rate):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        x.tofile(td / "x.bin")
        t0 = time.perf_counter()
        mtscomp.compress(td / "x.bin", td / "x.cbin", td / "x.ch", sample_rate=float(rate), n_channels=x.shape[1],
                         dtype=x.dtype, n_threads=1, check_after_compress=False, chunk_duration=1., quiet=True)
        t1 = time.perf_counter()
        r = mtscomp.Reader(n_threads=1, check_after_decompress=False, quiet=True)
        r.open(td / "x.cbin", td / "x.ch")
        y = np.ascontiguousarray(r[:])
        r.close()
        t2 = time.perf_counter()
        size = (td / "x.cbin").stat().st_size + (td / "x.ch").stat().st_size
    return size, t1 - t0, t2 - t1, y


def muxpred_codec(layout):
    if layout == "np1":
        def applies(rec, chunk_shape):
            return chunk_shape[1] == 384 and "Neuropixels" in rec.probe
        desc = ("muxpred with the Neuropixels 1.0 multichannel model (per-channel LPC, then prediction from "
                "neighboring channels and the previous ADC slot), adaptive range coding")
    else:
        def applies(rec, chunk_shape):
            return True
        desc = "muxpred per-channel model (per-channel LPC, adaptive range coding)"
    return Codec(name=f"muxpred-{layout}", family="muxpred", description=desc,
                 encode=lambda x: muxpred.encode(x, "np1" if layout == "np1" else None),
                 decode=lambda b, shape, dtype: muxpred.decode(b), applies=applies, params=dict(layout=layout))


def all_codecs():
    upto = bd.time_blocks                                      # blocks of up to 2000 samples x all channels
    one = lambda s: (s[0], 1)                                  # noqa: E731  blocks of one channel, whole chunk
    return [
        gzip_codec(4),
        blosc2_codec("blosc2-zstd6-bitshuffle", "Blosc2 zstd level 6 with bitshuffle, default block shape",
                     (F.BITSHUFFLE,), 6, None),
        blosc2_codec("blosc2-zstd9-bitshuffle", "Blosc2 zstd level 9 with bitshuffle, default block shape",
                     (F.BITSHUFFLE,), 9, None),
        blosc2_codec("blosc2-zstd6-bitshuffle-1ch", "Blosc2 zstd 6 with bitshuffle, one-channel blocks",
                     (F.BITSHUFFLE,), 6, one),
        blosc2_codec("blosc2-zstd1-bytedelta-1ch",
                     "Blosc2 shuffle then bytedelta (stock filters), zstd level 1, one-channel blocks",
                     (F.SHUFFLE, F.BYTEDELTA), 1, one, filters_meta=(0, 2)),
        blosc2_codec("blosc2-zstd1-bytedelta",
                     "Blosc2 shuffle then bytedelta (stock filters), zstd level 1, blocks of up to 2000 samples x all "
                     "channels", (F.SHUFFLE, F.BYTEDELTA), 1, upto, filters_meta=(0, 2)),
        deltazig_format_codec("trial"),
        deltazig_format_codec("trial", split="none"),
        deltazig_format_codec("mode0"),
        deltazig_format_codec("mode1"),
        deltazig_pr13_codec(),
        deltazig_pr13_codec(prediction=True),
        deltazig_groups_codec(64),
        deltazig_groups_codec(16),
        deltazig_groups_codec(1),
        pcodec_codec(8, False),
        pcodec_codec(8, True),
        pcodec_codec(12, True),
        wavpack_codec(3),
        Codec(name="mtscomp", family="mtscomp",
              description="mtscomp with the IBL defaults (zlib, time difference, 1 s chunks), run on whole segments",
              run_segment=mtscomp_segment),
        muxpred_codec("perchannel"),
        muxpred_codec("np1"),
    ]


def select(names=None):
    """The codecs named, or with no names every codec that the installed libraries can run."""
    codecs = all_codecs()
    if not names:
        return [c for c in codecs if c.available()]
    by = {c.name: c for c in codecs}
    missing = [n for n in names if n not in by]
    if missing:
        raise KeyError(f"unknown codecs: {missing}")
    unavailable = [n for n in names if not by[n].available()]
    if unavailable:
        raise RuntimeError(f"the installed libraries cannot run {unavailable}; the deltazig-v0.1 configurations need "
                           "a build of the deltazig repository's main branch, the deltazig-groups configurations a "
                           "build of its column-groups branch, and the deltazig-pr13 configurations a build of its "
                           "pull request 13, named by DELTAZIG_LIBRARY")
    return [by[n] for n in names]
