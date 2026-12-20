"""Read-only, uniform preheat review and displacement references.

The caller verifies archive identities and accepted status before creating a reference.
Neither a thermal record nor a displacement origin confers solver or instrument authority.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ..thermal_transfer.member_temperature import (
    ArchiveStart,
    MemberTemperatureReview,
    _real,
)


def _digest(value):
    if type(value) is not str or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("expected lowercase SHA256")


def _temperature(value):
    t = _real(value)
    if t < -273.15:
        raise ValueError("invalid absolute temperature")
    return t


@dataclass(frozen=True, slots=True)
class PreloadReference:
    """An externally verified compressive state. Load is a positive magnitude."""

    member_revision: str
    mesh_revision: str
    receipt_sha256: str
    generation: int
    load_N: float
    initial_C: float

    def __post_init__(self):
        for value in (self.member_revision, self.mesh_revision, self.receipt_sha256):
            _digest(value)
        if type(self.generation) is not int or self.generation <= 0 or _real(self.load_N) <= 0:
            raise ValueError("positive accepted generation and preload required")
        object.__setattr__(self, "load_N", float(self.load_N))
        object.__setattr__(self, "initial_C", _temperature(self.initial_C))


@dataclass(frozen=True, slots=True)
class PrescribedStart:
    """Independent model declaration for an archive with no frame at ignition."""

    manifest_sha256: str
    evidence_sha256: str
    initial_C: float

    def __post_init__(self):
        _digest(self.manifest_sha256)
        _digest(self.evidence_sha256)
        if self.manifest_sha256 == self.evidence_sha256:
            raise ValueError("separate initial condition evidence required")
        object.__setattr__(self, "initial_C", _temperature(self.initial_C))


@dataclass(frozen=True, slots=True)
class InitialSection:
    archive: ArchiveStart
    initial_C: float
    prescription: PrescribedStart | None


@dataclass(frozen=True, slots=True)
class PreheatReview:
    preload: PreloadReference
    sections: tuple[InitialSection, ...]


def review_preheat(
    field: MemberTemperatureReview,
    preload: PreloadReference,
    *,
    expected_parent: PreloadReference,
    prescribed: Iterable[PrescribedStart] = (),
) -> PreheatReview:
    """Compare the heating request's parent with the accepted preload and the source mesh.

    No substitution for a missing temperature sample is made. The separately declared
    value at ignition says nothing about the interval up to the first stored frame.
    """
    if type(preload) is not PreloadReference or preload != expected_parent:
        raise ValueError("preload does not match heating parent")
    if (field.member_revision, field.mesh_revision) != (
        preload.member_revision,
        preload.mesh_revision,
    ):
        raise ValueError("foreign member or mesh revision")
    roster = {(h.span.section_id, h.span.manifest_sha256) for h in field.histories}
    sources = {(a.section_id, a.manifest_sha256) for a in field.archive_starts}
    if not roster or sources != roster or len(sources) != len(field.archive_starts):
        raise ValueError("incomplete archive start roster")
    declarations = {}
    for entry in prescribed:
        if type(entry) is not PrescribedStart or entry.manifest_sha256 in declarations:
            raise ValueError("one declaration per delayed source required")
        declarations[entry.manifest_sha256] = entry

    result = []
    for archive in field.archive_starts:
        first = _real(archive.first_s)
        low, high = _temperature(archive.minimum_C), _temperature(archive.maximum_C)
        if first < 0 or low > high:
            raise ValueError("invalid first archive frame")
        if first == 0:
            if low != preload.initial_C or high != preload.initial_C:
                raise ValueError("recorded initial field disagrees with uniform preload")
            entry = None
        else:
            entry = declarations.pop(archive.manifest_sha256, None)
            if entry is None or entry.initial_C != preload.initial_C:
                raise ValueError("missing or incompatible prescribed initial condition")
        result.append(InitialSection(archive, preload.initial_C, entry))
    if declarations:
        raise ValueError("unused declaration or attempted override of recorded initial field")
    return PreheatReview(preload, tuple(result))


def displacement_datums(clock, u_mm, preload_mm):
    """Return seconds, total mm, change from preload and change from first output.

    Use the signed total displacement of a single channel. Preserve the first output
    time. The four columns do not define the experimental instrument's physical zero.
    """
    t, u = np.asarray(clock), np.asarray(u_mm)
    if (
        t.ndim != 1
        or not t.size
        or u.shape != t.shape
        or any(a.dtype.kind not in "iuf" for a in (t, u))
    ):
        raise ValueError("real displacement history and clock required")
    t, u = t.astype(float), u.astype(float)
    reference = _real(preload_mm)
    if not np.isfinite(t).all() or t[0] < 0 or np.any(t[1:] <= t[:-1]):
        raise ValueError("invalid displacement clock")
    with np.errstate(over="ignore", invalid="ignore"):
        rows = np.column_stack([t, u, u - reference, u - u[0]])
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite displacement or difference")
    return rows
