"""Source-bound private research inputs. No authorization or preset resolution."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite

import numpy as np

from ..material_registry import Rights, SourceRef, compute_material_digest, text
from ..section import MaterialTable
from .tables import supplied_table

_ENTHALPY = ("law", "T_C", "k_W_mK", "Cv_J_m3K", "H20_J_m3")
_PRIMITIVE = ("law", "T_C", "k_W_mK", "rho_kg_m3", "cp_J_kgK")
_FAMILIES = ("steel", "concrete", "gypsum_board", "sprayed_fireproofing")


def _series(raw: bytes, source: SourceRef):
    """Read one named series from the exact source bytes, preserving row order."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = tuple(next(reader, ()))
    if columns not in (_ENTHALPY, _PRIMITIVE):
        raise ValueError("expected a supported SI thermal property header")
    points = []
    for row in reader:
        if len(row) != len(columns) or not row[0].strip():
            raise ValueError("incomplete property row")
        if row[0] == source.source_preset_id:
            points.append(tuple(float(item) for item in row[1:]))
    if len(points) < 2:
        raise ValueError("at least two knots required for the requested series")
    return columns, np.array(points, dtype=float).T


def _load(raw: bytes, source: SourceRef) -> tuple[str, MaterialTable]:
    columns, (temperature, k, first, second) = _series(raw, source)
    if columns == _PRIMITIVE:
        return "PRIMITIVE", supplied_table(temperature, k, first, second, source=source.locator)
    # A tabulated volumetric enthalpy is authoritative. Preserve the measured
    # or calculated Cv column independently, including through phase changes.
    reference = second[temperature == 20.0]
    if reference.size != 1 or reference[0] != 0.0:
        raise ValueError("H20 requires a single explicit zero at 20 degrees C")
    return "H20", MaterialTable(temperature, k, first, second)


@dataclass(frozen=True, slots=True, init=False)
class ThermalRecord:
    """One immutable SI series, its source, declared scope and numeric fingerprint.

    The range describes the supplied knots. It makes no claim about experimental
    validity, transfer to another product, or a fire resistance rating.
    """

    family: str
    revision: str
    source: SourceRef
    rights: Rights
    storage: str
    temperature_range_C: tuple[float, float]
    digest: str
    _columns: tuple[bytes, ...] = field(repr=False)

    def __init__(
        self, family: str, revision: str, source: SourceRef, rights: Rights, raw: bytes
    ) -> None:
        if type(family) is not str or family not in _FAMILIES:
            raise ValueError("unsupported material family")
        text(revision)
        if type(source) is not SourceRef or source.verification_kind != "RECOMPUTED_BYTES":
            raise ValueError("a local source with recomputed bytes is required")
        if type(rights) is not Rights or type(raw) is not bytes:
            raise TypeError("expected explicit rights metadata and immutable source bytes")
        source.verify_bytes(raw)
        storage, table = _load(raw, source)
        domain = (float(table.temperature_C[0]), float(table.temperature_C[-1]))
        cols = tuple(
            a.astype("<f8", copy=False).tobytes()
            for a in (
                table.temperature_C,
                table.conductivity_W_mK,
                table.volumetric_heat_capacity_J_m3K,
                table.enthalpy_J_m3,
            )
        )
        digest = compute_material_digest(
            {
                "schema": "thermal-record/1",
                "family": family,
                "revision": revision,
                "source": source.record(),
                "rights": rights.record(),
                "storage": storage,
                "range_C": domain,
                "column_sha256": [sha256(b).hexdigest() for b in cols],
            }
        )
        for name, value in (
            ("family", family),
            ("revision", revision),
            ("source", source),
            ("rights", rights),
            ("storage", storage),
            ("temperature_range_C", domain),
            ("digest", digest),
            ("_columns", cols),
        ):
            object.__setattr__(self, name, value)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.family, self.source.source_preset_id, self.revision

    def require_range(self, low_C: float, high_C: float) -> None:
        """Reject unsupported ranges before preparing a solver."""
        lo, hi = self.temperature_range_C
        for value in (low_C, high_C):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError("expected finite temperature endpoints")
        if not lo <= low_C <= high_C <= hi:
            raise ValueError("requested temperatures outside the recorded range")

    def _snapshot(self) -> MaterialTable:
        return MaterialTable(*(np.frombuffer(b, dtype="<f8") for b in self._columns))

    def review(self, temperature_C):
        """Evaluate the stored k, Cv and H columns for internal comparison only."""
        values = np.asarray(temperature_C)
        if values.dtype.kind not in "fiu" or not values.size or not np.isfinite(values).all():
            raise ValueError("expected finite numeric temperatures")
        self.require_range(float(values.min()), float(values.max()))
        return self._snapshot().at(values)[:3]

    def solver_table(self, low_C: float, high_C: float) -> MaterialTable:
        """Return an independent table only for an explicitly scoped development use."""
        scope = "SYNTHETIC_V1" if self.source.is_fictional else "PRIVATE_RESEARCH"
        if self.rights.rights_status == "PENDING" or scope not in self.rights.allowed_scope:
            raise PermissionError("no declared research use for this series")
        self.require_range(low_C, high_C)
        return self._snapshot()


@dataclass(frozen=True, slots=True)
class ThermalCatalog:
    """Keep each family, series and revision unique. Never guess the latest revision."""

    records: tuple[ThermalRecord, ...]

    def __post_init__(self):
        if type(self.records) is not tuple or any(
            type(r) is not ThermalRecord for r in self.records
        ):
            raise TypeError("expected a tuple of thermal records")
        if len({r.key for r in self.records}) != len(self.records):
            raise ValueError("duplicate family, series and revision")

    def lookup(self, family: str, series: str, revision: str) -> ThermalRecord:
        key = family, series, revision
        for record in self.records:
            if record.key == key:
                return record
        raise KeyError(key)
