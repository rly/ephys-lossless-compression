import json

import numcodecs
import numpy as np
import pytest

from elc import codecs, deltazig_c, manifest
from elc.extract import extract_zarr, starts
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
@pytest.mark.parametrize("codec", codecs.all_codecs(), ids=lambda c: c.name)
def test_codec_roundtrip(codec, channels):
    """Every codec must reproduce the chunk exactly through the runner, which compares every decoded chunk."""
    rec = recording()
    rows = 3000
    x = signal(2 * rows, channels)
    if not codec.applies(rec, (rows, channels)):
        pytest.skip("codec does not apply to this layout")
    if codec.name.startswith("deltazig-groups") and not deltazig_c.supports_column_groups():
        pytest.skip("the deltazig library was not built from the column-groups branch")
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
