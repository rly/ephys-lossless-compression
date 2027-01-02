"""The recordings listed in datasets.toml and the local paths of their segments.

ELC_MANIFEST names another list in the same format, such as heldout_datasets.toml.
"""
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = Path(os.environ.get("ELC_MANIFEST", REPO / "datasets.toml"))


def data_dir() -> Path:
    """Directory that holds the extracted segments (ELC_DATA, or data/ in the repository)."""
    return Path(os.environ.get("ELC_DATA", REPO / "data"))


@dataclass
class Recording:
    id: str
    source: str
    band: str
    rate: float
    probe: str
    lab: str
    seconds: float
    positions: list[float]
    dandiset: str | None = None
    asset: str | None = None
    series: str | None = None
    url: str | None = None
    channels: int | None = None
    raw: bool = True
    notes: str = ""
    start: int | None = None
    samples: int | None = None
    channel_range: list[int] | None = None
    whole_segment: bool = False
    member: str | None = None
    cbin_offset: int | None = None
    ch_range: list[int] | None = None
    group_name: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def segment_samples(self) -> int:
        """Rows in one segment: `samples` if given, else `seconds` of data."""
        return self.samples if self.samples is not None else int(round(self.seconds * self.rate))

    @property
    def chunk_samples(self) -> int:
        """Rows in one benchmark chunk: the whole segment if `whole_segment`, else one second of data."""
        return self.segment_samples if self.whole_segment else int(round(self.rate))

    @property
    def group(self) -> str:
        """The group the recording is summarized in."""
        if self.group_name:
            return self.group_name
        if not self.raw:
            return "Not as acquired"
        if self.band == "lf":
            return "Neuropixels LF band" if "Neuropixels" in self.probe else "LFP, other probes"
        if "Neuropixels 2.0" in self.probe:
            return "Neuropixels 2.0"
        if "Neuropixels" in self.probe:
            return "Neuropixels 1.0 AP band"
        return "Wideband, other probes"

    def segment_path(self, position: float) -> Path:
        return data_dir() / "segments" / self.id / f"p{int(round(position * 100)):02d}.npy"

    def segment_paths(self) -> list[Path]:
        return [self.segment_path(p) for p in self.positions]


def load(path: Path = MANIFEST) -> list[Recording]:
    with open(path, "rb") as f:
        m = tomllib.load(f)
    defaults = m["defaults"]
    out = []
    known = set(Recording.__dataclass_fields__)
    for r in m["recording"]:
        r = dict(r)
        if "group" in r:
            r["group_name"] = r.pop("group")
        seconds = r.pop("seconds", defaults["seconds"][r["band"]])
        positions = r.pop("positions", [0.0] if "start" in r else defaults["positions"])
        extra = {k: r.pop(k) for k in list(r) if k not in known}
        out.append(Recording(seconds=seconds, positions=positions, extra=extra, **r))
    ids = [r.id for r in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate recording ids in the manifest")
    return out


def select(ids: list[str] | None) -> list[Recording]:
    recs = load()
    if not ids:
        return recs
    by_id = {r.id: r for r in recs}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"unknown recording ids: {missing}")
    return [by_id[i] for i in ids]
