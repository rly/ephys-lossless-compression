import numpy as np
import pytest

from elc import codecs, manifest
from elc.extract import starts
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


def test_fixed_start_is_used_and_checked():
    rec = manifest.Recording(id="t", source="dandi", band="ap", rate=100.0, probe="", lab="", seconds=10,
                             positions=[0.0], start=300, samples=500)
    assert starts(2000, rec) == [300]
    with pytest.raises(ValueError):
        starts(799, rec)
