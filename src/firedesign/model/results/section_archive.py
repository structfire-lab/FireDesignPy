"""Pinned nodal TRI3 data shared by thermal producers and structural projections."""

import io
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..structural_fire.preheat import _digest
from ..thermal_transfer.member_temperature import _real


@dataclass(frozen=True, slots=True)
class NodalSectionArchive:
    station_id: str
    station_m: float
    path: Path
    archive_sha256: str

    def __post_init__(self):
        if not isinstance(self.station_id, str) or not self.station_id.strip():
            raise ValueError("source station ID required")
        s = _real(self.station_m)
        if s < 0:
            raise ValueError("nonnegative source station coordinate required")
        _digest(self.archive_sha256)
        object.__setattr__(self, "station_m", s)
        object.__setattr__(self, "path", Path(self.path))

    def read_arrays(self):
        """Read a fresh copy of the pinned archive. Projection checks remain separate."""
        return _read_source(self.path, self.archive_sha256)


def _read_source(path, pin):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != pin:
        raise ValueError("nodal field archive SHA256 mismatch")
    with np.load(io.BytesIO(payload), allow_pickle=False) as raw:
        keys = {"nodes_m", "triangles", "material_id", "time_s", "temperature_C"}
        if len(raw.files) != len(keys) or set(raw.files) != keys:
            raise ValueError("expected a nodal TRI3 field archive")
        return {key: raw[key] for key in keys}
