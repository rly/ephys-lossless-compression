import re

from elc import manifest


def sources(recording):
    """Names that two entries share if they come from the same file, session or animal."""
    out = {recording.id, recording.asset, recording.url, (recording.url, recording.member)}
    out |= set(re.findall(r"ecephys_(\d{6})_", recording.url or ""))  # the animal of an AIND session
    out |= set(re.findall(r"raw-data/(\d+)/", recording.url or ""))  # an Allen Institute session
    return out - {None, (None, None)}


def test_no_held_out_recording_is_in_the_benchmark():
    """A recording in both lists would be counted as unseen although the encoder was tuned on it."""
    seen = set().union(*(sources(r) for r in manifest.load(manifest.REPO / "datasets.toml")))
    for recording in manifest.load(manifest.REPO / "heldout_datasets.toml"):
        assert not sources(recording) & seen, recording.id
