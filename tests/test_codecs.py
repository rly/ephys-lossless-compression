import json
import zipfile
import zlib

import numcodecs
import numpy as np
import pytest

from elc import codecs, manifest
from elc import extract as extract_module
from elc.extract import extract_cbin, extract_zarr, extract_zip, starts
from elc.run import run_chunked, run_segment

RNG = np.random.default_rng(0)


def recording(probe="Neuropixels 1.0"):
    return manifest.Recording(id="t", source="dandi", band="ap", rate=3000.0, probe=probe, lab="", seconds=2,
                              positions=[0.5])


def signal(rows, channels):
    """Correlated noise with a few full-scale values, which exercises escape codes and the wrapping arithmetic."""
    x = np.cumsum(RNG.normal(0, 4, (rows, channels)), axis=0)
    x += np.cumsum(RNG.normal(0, 2, rows))[:, None]
    x = np.clip(x, -30000, 30000).astype(np.int16)
    x[5, 0], x[6, 0], x[7, -1] = 32767, -32768, -32768
    return x


@pytest.mark.parametrize("channels", [384, 32, 1])
@pytest.mark.parametrize("codec", codecs.select(), ids=lambda c: c.name)
def test_codec_roundtrip(codec, channels):
    """Every codec that a run with no --codecs selects must reproduce the chunk exactly through the runner, which
    compares every decoded chunk."""
    rec = recording()
    rows = 3000
    x = signal(2 * rows, channels)
    if not codec.applies(rec, (rows, channels)):
        pytest.skip("codec does not apply to this layout")
    if codec.run_segment is not None:
        n, nbytes, _, _ = run_segment(codec, x, rows, rec.rate)
    else:
        n, nbytes, _, _ = run_chunked(codec, x, rows)
    assert n == 2 and nbytes > 0


def test_runner_detects_a_lossy_codec():
    """The runner's comparison is what makes every result lossless, so it must reject a codec that is not."""
    bad = codecs.Codec(name="bad", family="", description="", encode=lambda x: x.tobytes(),
                       decode=lambda b, shape, dtype: np.frombuffer(b, dtype).reshape(shape) & ~np.int16(1))
    with pytest.raises(AssertionError):
        run_chunked(bad, signal(6000, 4), 3000)


def test_manifest_entries_are_complete():
    for rec in manifest.load():
        if rec.source == "dandi":
            assert rec.dandiset and rec.asset and rec.series, rec.id
        elif rec.source == "s3":
            assert rec.url and rec.channels, rec.id
        elif rec.source == "zarr":
            assert rec.url, rec.id
        elif rec.source == "cbin":
            assert rec.url and rec.cbin_offset and len(rec.ch_range) == 2, rec.id
        elif rec.source == "zip":
            assert rec.url and rec.channels and rec.member, rec.id
        else:
            raise AssertionError(f"{rec.id}: unknown source {rec.source}")
        assert rec.band in ("ap", "wideband", "lf"), rec.id
        assert rec.whole_segment or rec.segment_samples >= 2 * rec.chunk_samples, rec.id
        assert not rec.extra, f"{rec.id}: unknown fields {rec.extra}"


def test_segment_starts_stay_inside_the_recording():
    rec = manifest.Recording(id="t", source="s3", band="ap", rate=100.0, probe="", lab="", seconds=10,
                             positions=[0.0, 0.5, 0.95])
    s = starts(2000, rec)
    assert s[0] == 0 and s[1] == 1000 and s[2] == 2000 - 1000
    with pytest.raises(ValueError):
        starts(999, rec)


def test_zarr_segments_match_the_stored_array(tmp_path):
    """Segments that start inside a stored chunk and span several chunks must be the rows of the full array."""
    x = signal(1000, 6)
    za = dict(zarr_format=2, shape=list(x.shape), chunks=[128, 6], dtype="<i2", order="C", fill_value=0, filters=None,
              compressor=numcodecs.Zstd(level=1).get_config())
    (tmp_path / ".zarray").write_text(json.dumps(za))
    for i in range(0, 1000, 128):
        block = np.zeros((128, 6), np.int16)
        block[:len(x[i:i + 128])] = x[i:i + 128]
        (tmp_path / f"{i // 128}.0").write_bytes(numcodecs.Zstd(level=1).encode(block))
    rec = manifest.Recording(id="t", source="zarr", band="ap", rate=100.0, probe="", lab="", seconds=3,
                             positions=[0.0, 0.33, 0.99], url=tmp_path.as_uri())
    got = list(extract_zarr(rec))
    assert [g[1] for g in got] == [0, 330, 700]
    for _, s, shape, seg, _ in got:
        assert shape == (1000, 6)
        np.testing.assert_array_equal(seg, x[s:s + 300])


def test_fixed_start_is_used_and_checked():
    rec = manifest.Recording(id="t", source="dandi", band="ap", rate=100.0, probe="", lab="", seconds=10,
                             positions=[0.0], start=300, samples=500)
    assert starts(2000, rec) == [300]
    with pytest.raises(ValueError):
        starts(799, rec)


def read_ranges_from(monkeypatch, blob):
    """Serve `blob` to the extractors in place of a remote file."""
    monkeypatch.setattr(extract_module, "http_range", lambda url, start, stop: blob[start:stop])
    monkeypatch.setattr(extract_module, "ranged_size", lambda url: len(blob))


def check_segments(got, x, c0, c1):
    assert [g[1] for g in got] == [0, 330, 700]
    for _, s, shape, seg, _ in got:
        assert shape == x.shape
        np.testing.assert_array_equal(seg, x[s:s + 300, c0:c1])


def test_cbin_segments_match_the_recording(monkeypatch):
    """mtscomp chunks hold wrapping time differences, one channel after another, and restart at each chunk."""
    x = signal(1000, 6)
    bounds, offsets, body = [0, 128, 256, 384, 512, 640, 768, 896, 1000], [0], b""
    for a, b in zip(bounds, bounds[1:]):
        d = np.diff(x[a:b], axis=0, prepend=np.zeros((1, 6), np.int16))
        body += zlib.compress(d.tobytes(order="F"))
        offsets.append(len(body))
    index = json.dumps(dict(algorithm="zlib", dtype="int16", do_time_diff=True, do_spatial_diff=False, chunk_order="F",
                            n_channels=6, chunk_bounds=bounds, chunk_offsets=offsets)).encode()
    read_ranges_from(monkeypatch, bytes(512) + body + index)
    start = 512 + len(body)
    rec = manifest.Recording(id="t", source="cbin", band="ap", rate=100.0, probe="", lab="", seconds=3, url="x",
                             positions=[0.0, 0.33, 0.99], channels=6, channel_range=[0, 5], cbin_offset=512,
                             ch_range=[start, start + len(index)])
    check_segments(list(extract_cbin(rec)), x, 0, 5)


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_zip_segments_match_the_recording(monkeypatch, tmp_path, method):
    x = signal(1000, 6)
    with zipfile.ZipFile(tmp_path / "a.zip", "w", method) as z:
        z.writestr("other.txt", "text")
        z.writestr("a/continuous.dat", x.tobytes())
    read_ranges_from(monkeypatch, (tmp_path / "a.zip").read_bytes())
    monkeypatch.setattr(extract_module, "ZIP_STEP", 1000)
    rec = manifest.Recording(id="t", source="zip", band="ap", rate=100.0, probe="", lab="", seconds=3, url="x",
                             positions=[0.0, 0.33, 0.99], channels=6, channel_range=[1, 6], member="a/continuous.dat")
    check_segments(list(extract_zip(rec)), x, 1, 6)
