"""Read-only member temperature review on straight reference geometry.

A station belongs to an element, so the two limits at a heating boundary may differ.
The caller supplies independent archive pins and section placement. Only archived times
are eligible. This module neither constructs a hot material nor advances solver state.
"""

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

from fireexchange import MemberField, MemberFrame

from .. import ModelGeometry
from ..geometry.member_mesh import MemberMesh, build_member_mesh


def _real(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("finite SI coordinate or time required")
    return float(value)


@dataclass(frozen=True, slots=True)
class SpanExposure:
    """Independently assigned fire exposure for one longitudinal region."""

    exposure_id: str
    compartment_id: str | None
    exposed: bool

    def __post_init__(self):
        if type(self.exposed) is not bool:
            raise ValueError("explicit exposure status required")
        if not isinstance(self.exposure_id, str) or not self.exposure_id.strip():
            raise ValueError("explicit exposure ID required")
        if self.compartment_id is None:
            if self.exposed:
                raise ValueError("exposed span requires a compartment ID")
        elif not isinstance(self.compartment_id, str) or not self.compartment_id.strip():
            raise ValueError("invalid compartment ID")


@dataclass(frozen=True, slots=True)
class ThermalSpan:
    """One whole-element interval and its expected section archive."""

    start_m: float
    end_m: float
    section_id: str
    manifest_sha256: str
    exposure: SpanExposure | None = None

    def __post_init__(self):
        start, end = _real(self.start_m), _real(self.end_m)
        if not 0 <= start < end:
            raise ValueError("positive ordered thermal span required")
        if not isinstance(self.section_id, str) or not self.section_id.strip():
            raise ValueError("explicit section ID required")
        pin = self.manifest_sha256
        if not isinstance(pin, str) or len(pin) != 64 or set(pin) - set("0123456789abcdef"):
            raise ValueError("expected manifest SHA256 required")
        if self.exposure is not None and not isinstance(self.exposure, SpanExposure):
            raise TypeError("SpanExposure required")
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "end_m", end)


@dataclass(frozen=True, slots=True)
class FiberLayout:
    """Source order is local to one archive. Preserve IDs and excluded area as supplied."""

    fiber_ids: tuple[int, ...]
    source_element_ids: tuple[int, ...]
    material_ids: tuple[int, ...]
    roles: tuple[str, ...]
    centroid_yz_m: tuple[tuple[float, float], ...]
    area_m2: tuple[float, ...]
    excluded_area_m2: float
    source_sha256: tuple[str, ...]
    mesh_sha256: str


@dataclass(frozen=True, slots=True)
class SourceStationWeight:
    station_id: str
    station_m: float
    source_sha256: str
    weight: float


@dataclass(frozen=True, slots=True)
class StationHistory:
    element_id: str
    station_m: float
    span: ThermalSpan
    layout: FiberLayout
    temperature_C: tuple[tuple[float, ...], ...]  # requested times, then source fibers
    source_stations: tuple[SourceStationWeight, ...] = ()


@dataclass(frozen=True, slots=True)
class ArchiveStart:
    """First stored frame across all stations and fibers of one pinned section."""

    section_id: str
    manifest_sha256: str
    first_s: float
    minimum_C: float
    maximum_C: float


@dataclass(frozen=True, slots=True)
class MemberTemperatureReview:
    member_id: str
    member_revision: str
    mesh_revision: str
    times_s: tuple[float, ...]
    histories: tuple[StationHistory, ...]
    archive_starts: tuple[ArchiveStart, ...] = ()


def _read(directory: Path, pin: str) -> MemberField:
    # MemberField.read validates the NPZ digest in the manifest. Keep the exact
    # approved manifest bytes throughout the read without modifying the archive.
    manifest = (directory / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != pin:
        raise ValueError("unexpected temperature manifest")
    with TemporaryDirectory() as scratch:
        snapshot = Path(scratch)
        (snapshot / "manifest.json").write_bytes(manifest)
        (snapshot / "arrays.npz").write_bytes((directory / "arrays.npz").read_bytes())
        return MemberField.read(snapshot)


def _layout(field: MemberField) -> FiberLayout:
    data = field.arrays
    return FiberLayout(
        tuple(map(int, data["fiber_id"])),
        tuple(map(int, data["source_element_id"])),
        tuple(map(int, data["material_id"])),
        tuple(map(str, data["material_role"])),
        tuple((float(y), float(z)) for y, z in data["centroid_yz_m"]),
        tuple(map(float, data["area_m2"])),
        field.excluded_area_m2,
        field.source_sha256,
        field.mesh_sha256,
    )


def _ordered(values):
    ordered = tuple(map(_real, values))
    if not ordered or any(b <= a for a, b in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("nonempty strictly increasing coordinates required")
    return ordered


def _span_pins(spans: tuple[ThermalSpan, ...], length_m: float) -> dict[str, str]:
    cursor = 0.0
    pins = {}
    section_exposures = {}
    exposure_ids = {}
    if any(s.exposure is not None for s in spans) and any(s.exposure is None for s in spans):
        raise ValueError("assign exposure to every span of the member")
    for span in spans:
        if span.start_m != cursor or span.end_m > length_m:
            raise ValueError("thermal spans must cover whole elements without gaps or overlap")
        if pins.setdefault(span.section_id, span.manifest_sha256) != span.manifest_sha256:
            raise ValueError("conflicting archive pins for one section")
        if section_exposures.setdefault(span.section_id, span.exposure) != span.exposure:
            raise ValueError("a section archive must belong to one exposure")
        if span.exposure is not None:
            label = span.exposure.exposure_id
            if exposure_ids.setdefault(label, span.exposure) != span.exposure:
                raise ValueError("exposure ID assigned to conflicting regions")
        cursor = span.end_m
    if cursor != length_m:
        raise ValueError("incomplete member coverage")
    return pins


def build_temperature_mesh(
    model: ModelGeometry,
    member_key: str,
    *,
    spans: Iterable[ThermalSpan],
    interior_stations_m: Iterable[float] = (),
) -> MemberMesh:
    """Retain model cuts and add every declared thermal boundary before sampling."""
    mesh = build_member_mesh(model, member_key, interior_stations_m)
    spans = tuple(spans)
    _span_pins(spans, mesh.length_m)
    cuts = {node.station_m for node in mesh.nodes[1:-1]}
    cuts.update(span.end_m for span in spans[:-1])
    if len(cuts) == len(mesh.nodes) - 2:
        return mesh
    return build_member_mesh(model, member_key, sorted(cuts))


def _station_weights(grid, s, *, uniform):
    if uniform:
        return ((0, 1.0),)
    right = bisect_left(grid, s)
    if grid[right] == s:
        return ((right, 1.0),)
    left = right - 1
    weight = float((s - grid[left]) / (grid[right] - grid[left]))
    return (left, 1.0 - weight), (right, weight)


def _source_stations(field, s):
    grid = field.arrays["s_m"]
    return tuple(
        SourceStationWeight(
            field.station_ids[index], float(grid[index]), field.source_sha256[index], weight
        )
        for index, weight in _station_weights(grid, s, uniform=field.mode == "uniform")
    )


def review_member_temperatures(
    model: ModelGeometry,
    member_key: str,
    mesh: MemberMesh,
    *,
    frame: MemberFrame,
    spans: Iterable[ThermalSpan],
    archives: Mapping[str, Path],
    stations_by_element_m: Mapping[str, Iterable[float]],
    times_s: Iterable[float],
) -> MemberTemperatureReview:
    """Sample every element at physical stations on the undeformed member.

    The exchange member_id is the model's human-readable member key. The returned
    identity is scoped to the project and mesh. The caller owns the span-to-archive
    assignment. Each archive retains its own fiber roster, with no cross-section join.
    """
    cuts = [node.station_m for node in mesh.nodes[1:-1]]
    if mesh != build_member_mesh(model, member_key, cuts):
        raise ValueError("foreign or stale reference mesh")
    frame = MemberFrame(**frame.metadata())
    a, b = mesh.nodes[0].reference_position_m, mesh.nodes[-1].reference_position_m
    if tuple(frame.origin_m) != a or not all(
        isclose((j - i) / mesh.length_m, x, rel_tol=0, abs_tol=1e-12)
        for i, j, x in zip(a, b, frame.basis[0], strict=True)
    ):
        raise ValueError("thermal frame disagrees with the ordered member chord")

    spans = tuple(spans)
    limits = {node.station_m for node in mesh.nodes}
    pins = _span_pins(spans, mesh.length_m)
    if any(span.end_m not in limits for span in spans):
        raise ValueError("thermal spans must cover whole elements")
    if set(archives) != set(pins):
        raise ValueError("incomplete member coverage or wrong section roster")
    if set(stations_by_element_m) != {e.element_id for e in mesh.elements}:
        raise ValueError("exact mesh element roster required")

    times = _ordered(times_s)
    fields, layouts = {}, {}
    starts = []
    for section, pin in pins.items():
        field = _read(Path(archives[section]), pin)
        if (
            field.member_id != member_key
            or field.section_id != section
            or field.length_m != mesh.length_m
            or field.frame.metadata() != frame.metadata()
        ):
            raise ValueError("temperature member, section or placement mismatch")
        if not set(times).issubset(field.arrays["time_s"]):
            raise ValueError("requested time missing from an archive")
        first = field.arrays["temperature_C"][:, 0, :]
        starts.append(
            ArchiveStart(
                section,
                pin,
                float(field.arrays["time_s"][0]),
                float(first.min()),
                float(first.max()),
            )
        )
        fields[section], layouts[section] = field, _layout(field)

    for span in spans:
        field = fields[span.section_id]
        if field.mode == "stations":
            grid = field.arrays["s_m"]
            if grid[0] > span.start_m or grid[-1] < span.end_m:
                raise ValueError("station field does not cover the thermal span")
            if span.exposure is not None and (span.start_m not in grid or span.end_m not in grid):
                raise ValueError("exposure boundaries require stored station limits")

    histories = []
    cached = {}
    index = 0
    for element in mesh.elements:
        if element.s_start_m == spans[index].end_m:
            index += 1
        span = spans[index]
        field = fields[span.section_id]
        stations = _ordered(stations_by_element_m[element.element_id])
        if stations[0] < element.s_start_m or stations[-1] > element.s_end_m:
            raise ValueError("station outside its owning element")
        for s in stations:
            key = (span.section_id, None if field.mode == "uniform" else s)
            if key not in cached:
                temperatures = tuple(tuple(map(float, field.at(s, time))) for time in times)
                cached[key] = temperatures, _source_stations(field, s)
            histories.append(
                StationHistory(element.element_id, s, span, layouts[span.section_id], *cached[key])
            )
    return MemberTemperatureReview(
        mesh.member_id,
        mesh.member_revision,
        mesh.mesh_revision,
        times,
        tuple(histories),
        tuple(starts),
    )
