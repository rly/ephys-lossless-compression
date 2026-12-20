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
    encode_indexed: Callable | None = None  # (chunk, index of the chunk in its segment) -> bytes, used if given
    decode: Callable | None = None          # (bytes, shape, dtype) -> array
    run_segment: Callable | None = None     # (segment, rate) -> (nbytes, encode_s, decode_s, decoded)
    applies: Callable = field(default=lambda rec, chunk_shape: True)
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
DZ = bd.Deltazig


def deltazig_sampled_codec(name, every, blocks):
    """deltazig with the mode chosen by bd.ModeSampler, which tries both modes on chunks 0, every, 2 * every, ... of
    each segment and uses the winner up to the next trial. Segments shorter than `every` chunks are tried on their first chunk only."""
    sampler = bd.ModeSampler(every)

    def enc(x, index):
        return sampler.encode(index, x, blocks(x.shape), filters=(F.DELTAZIG, F.SHUFFLE), codec=bd.Codec.ZSTD,
                              clevel=1)
    return Codec(name=name, family="deltazig",
                 description=f"Blosc2 deltazig, with or without a Haar transform across channels as chosen by trials "
                             f"of both on every {every}th chunk of a segment (starting with the first), then shuffle, "
                             f"zstd level 1, blocks of up to 2000 samples x all channels",
                 encode_indexed=enc, decode=_b2_decode,
                 params=dict(filters=[F.DELTAZIG, F.SHUFFLE], clevel=1, codec=bd.Codec.ZSTD, trial_every=every))


# --- the deltazig format through its C library

def deltazig_format_codec():
    return Codec(name="deltazig-v0.1", family="deltazig",
                 description="the deltazig format, version 0.1 (a draft), through its C library, with the settings that "
                             "its specification recommends: tiles of up to 2000 samples x all channels, with or without a "
                             "Haar transform across channels as chosen by a trial of both on the first tile of each "
                             "chunk, and zstd level 1 on each byte plane",
                 encode=deltazig_c.encode, decode=deltazig_c.decode,
                 params=dict(mode="trial", zstd_level=1))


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
    group = lambda k: (lambda s: (s[0], min(k, s[1])))         # noqa: E731  blocks of k channels, whole chunk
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
        # deltazig configurations use zstd level 1 and blocks of up to 2000 samples by all channels, chosen by
        # blosc2_deltazig.time_blocks to divide the chunk length where possible, unless the name says otherwise. At zstd levels up to
        # 5, Blosc2 compresses each byte stream of a shuffled block separately, so the high bytes, which deltazig makes
        # nearly constant, are compressed on their own.
        blosc2_codec("deltazig", "Blosc2 deltazig then shuffle, zstd level 1, blocks of up to 2000 samples x all "
                     "channels", (F.DELTAZIG, F.SHUFFLE), 1, upto, family="deltazig"),
        blosc2_codec("deltazig-1ch", "Blosc2 deltazig then shuffle, zstd level 1, one-channel blocks",
                     (F.DELTAZIG, F.SHUFFLE), 1, one, family="deltazig"),
        blosc2_codec("deltazig-64ch", "Blosc2 deltazig then shuffle, zstd level 1, blocks of 64 channels",
                     (F.DELTAZIG, F.SHUFFLE), 1, group(64), family="deltazig"),
        blosc2_codec("deltazig-haar", "Blosc2 deltazig with a Haar transform across channels, then shuffle, "
                     "zstd level 1, blocks of up to 2000 samples x all channels", (F.DELTAZIG, F.SHUFFLE), 1, upto,
                     filters_meta=(DZ.TIME_HAAR,), family="deltazig"),
        blosc2_codec("deltazig-auto", "Blosc2 deltazig, with or without a Haar transform across channels, "
                     "whichever compresses each chunk better, then shuffle, zstd level 1, blocks of up to 2000 "
                     "samples x all channels", (F.DELTAZIG, F.SHUFFLE), 1, upto, filters_meta=(DZ.AUTO,),
                     family="deltazig"),
        deltazig_sampled_codec("deltazig-sampled", 64, upto),
        deltazig_format_codec(),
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
    codecs = all_codecs()
    if not names:
        return codecs
    by = {c.name: c for c in codecs}
    missing = [n for n in names if n not in by]
    if missing:
        raise KeyError(f"unknown codecs: {missing}")
    return [by[n] for n in names]
