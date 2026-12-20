"""Project nodal thermal histories to every accepted station of one member."""

from dataclasses import dataclass

import numpy as np

from fireexchange import MemberFrame

from ..ambient import Association
from ..ambient.mesh import AmbientMemberRun
from ..thermal_transfer.member_temperature import SpanExposure, _ordered, _real, _station_weights
from ..thermal_transfer.projected_station import (
    _check_frame,
    _initial_request,
    _selected_temperatures,
    _station_binding,
    _structural_order,
)
from ..results.section_archive import NodalSectionArchive, _read_source
from ..thermal_transfer.tri3_temperature import Tri3Projection, _mesh, _numbers, prepare_tri3_projection


@dataclass(frozen=True, slots=True)
class ProjectedSpan:
    """One exposure region with a uniform field or an ordered grid of archives."""

    start_m: float
    end_m: float
    exposure: SpanExposure
    uniform: bool
    archives: tuple[NodalSectionArchive, ...]

    def __post_init__(self):
        a, b = _real(self.start_m), _real(self.end_m)
        if not 0 <= a < b or not isinstance(self.exposure, SpanExposure):
            raise ValueError("positive span and explicit exposure required")
        archives = tuple(self.archives)
        if type(self.uniform) is not bool or not all(
            type(archive) is NodalSectionArchive for archive in archives
        ):
            raise ValueError("explicit uniform or station-based nodal archive assignment required")
        if self.uniform:
            if len(archives) != 1:
                raise ValueError("uniform span requires one nodal archive")
        else:
            grid = _ordered(archive.station_m for archive in archives)
            if grid[0] != a or grid[-1] != b:
                raise ValueError("station fields must store both exposure boundary limits")
            if len({archive.station_id for archive in archives}) != len(archives) or len(
                {archive.archive_sha256 for archive in archives}
            ) != len(archives):
                raise ValueError("distinct station archive IDs and source hashes required")
        object.__setattr__(self, "start_m", a)
        object.__setattr__(self, "end_m", b)
        object.__setattr__(self, "archives", archives)


@dataclass(frozen=True, slots=True)
class ProjectedDonor:
    station_id: str
    station_m: float
    archive_sha256: str
    mesh_sha256: str
    weight: float


@dataclass(frozen=True, slots=True)
class ProjectedMemberStation:
    element_id: str
    station_id: str
    section_revision: str
    station_m: float
    node_id: str | None
    end: str | None
    span: ProjectedSpan
    fiber_ids: tuple[str, ...]
    source_fiber_ids: tuple[int, ...]
    donors: tuple[ProjectedDonor, ...]
    temperatures_C: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class ProjectedMemberPrecheck:
    ambient_parent: Association
    member_key: str
    member_revision: str
    mesh_revision: str
    times_s: tuple[float, ...]
    projections: tuple[Tri3Projection, ...]
    stations: tuple[ProjectedMemberStation, ...]

    def ends_at(self, node_id: str) -> tuple[ProjectedMemberStation, ...]:
        limits = tuple(site for site in self.stations if site.node_id == node_id and site.end)
        if not limits:
            raise KeyError(node_id)
        return limits


def _element_spans(mesh, spans):
    cursor = 0.0
    cuts = {node.station_m for node in mesh.nodes}
    by_label = {}
    for span in spans:
        if type(span) is not ProjectedSpan or span.start_m != cursor or span.end_m not in cuts:
            raise ValueError("projected spans must cover whole elements without gaps or overlap")
        label = span.exposure.exposure_id
        if by_label.setdefault(label, span.exposure) != span.exposure:
            raise ValueError("exposure ID assigned to conflicting regions")
        if any(archive.station_m > mesh.length_m for archive in span.archives):
            raise ValueError("source station outside member")
        cursor = span.end_m
    if cursor != mesh.length_m:
        raise ValueError("incomplete projected member coverage")
    index = 0
    for element in mesh.elements:
        if element.s_start_m == spans[index].end_m:
            index += 1
        yield element, spans[index]


def _archive_fields(spans, target, times, initial, *, full_grid=False):
    projections = {}
    fields = {}
    for span in spans:
        for source in span.archives:
            key = (source.path, source.archive_sha256)
            if key in fields:
                continue
            raw = _read_source(*key)
            if full_grid and not np.array_equal(raw["time_s"], times):
                raise ValueError("planar binding requires every original donor time knot")
            mesh = {key: raw[key] for key in ("nodes_m", "triangles", "material_id")}
            *_, mesh_sha = _mesh(**mesh)
            if mesh_sha not in projections:
                projections[mesh_sha] = prepare_tri3_projection(**mesh, **target)
            data = _selected_temperatures(projections[mesh_sha], raw, times, initial)
            fields[key] = mesh_sha, data
    return projections, fields


def _checked_rows(owned, projections, fields, law_map):
    payloads = {}
    for interval, span, segment, bindings in owned:
        archive_keys = tuple((source.path, source.archive_sha256) for source in span.archives)
        grid = tuple(source.station_m for source in span.archives)
        for site, binding in zip(segment.stations, bindings, strict=True):
            sources = _station_weights(grid, site.s_m, uniform=span.uniform)
            donors = []
            weighted = []
            for index, weight in sources:
                source, key = span.archives[index], archive_keys[index]
                mesh_sha, data = fields[key]
                donors.append(
                    ProjectedDonor(
                        source.station_id, source.station_m, source.archive_sha256, mesh_sha, weight
                    )
                )
                weighted.append((key, weight, data))
            # All donors share the same explicit target partition but may have different meshes.
            ids, columns = _structural_order(projections[donors[0].mesh_sha256], binding, law_map)
            cache_key = columns, tuple((key, weight) for key, weight, _ in weighted)
            if cache_key not in payloads:
                if len(weighted) == 1:
                    values = weighted[0][2][:, columns]
                else:
                    (_, left, a), (_, right, b) = weighted
                    values = left * a[:, columns] + right * b[:, columns]
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite interpolated temperature")
                payloads[cache_key] = tuple(map(tuple, values.tolist()))
            if site.s_m == interval.s_start_m:
                node, end = interval.i_node_id, "i"
            elif site.s_m == interval.s_end_m:
                node, end = interval.j_node_id, "j"
            else:
                node, end = None, None
            yield ProjectedMemberStation(
                interval.element_id,
                site.station_id,
                segment.section_revision,
                site.s_m,
                node,
                end,
                span,
                tuple(binding["fiber_id"]),
                ids,
                tuple(donors),
                payloads[cache_key],
            )


def _prepare_target(
    frame, target_vertices_yz_m, target_fiber_id, target_material_id, excluded_material_ids
):
    if not isinstance(frame, MemberFrame):
        raise TypeError("member frame required")
    return dict(
        frame=MemberFrame(**frame.metadata()),
        target_vertices_yz_m=_numbers(target_vertices_yz_m),
        target_fiber_id=_numbers(target_fiber_id, integer=True),
        target_material_id=_numbers(target_material_id, integer=True),
        excluded_material_ids=tuple(excluded_material_ids),
    )


def _owned_stations(session, point, mesh, member, pairs, frame):
    owned = []
    for (interval, span), segment in zip(pairs, member.segments, strict=True):
        _check_frame(mesh, segment, frame)
        coords = _ordered(site.s_m for site in segment.stations)
        if coords[0] != interval.s_start_m or coords[-1] != interval.s_end_m:
            raise ValueError("accepted station roster must include both element ends")
        bindings = tuple(_station_binding(session, point, segment, s) for s in segment.stations)
        owned.append((interval, span, segment, bindings))
    return tuple(owned)


def _review_member(mesh, member_key, parent, times, initial, spans, target, law_map, owned):
    projections, fields = _archive_fields(spans, target, times, initial)
    stations = tuple(_checked_rows(owned, projections, fields, law_map))
    return ProjectedMemberPrecheck(
        parent,
        member_key,
        mesh.member_revision,
        mesh.mesh_revision,
        times,
        tuple(projections.values()),
        stations,
    )


def precheck_projected_member(
    run: AmbientMemberRun,
    point,
    member_key: str,
    *,
    expected_parent: Association,
    frame: MemberFrame,
    spans,
    target_vertices_yz_m,
    target_fiber_id,
    target_material_id,
    excluded_material_ids,
    law_index_by_material,
    times_s,
    initial_temperature_C,
) -> ProjectedMemberPrecheck:
    """Transfer verified thermal fields over a prismatic member's accepted mesh."""
    if type(run) is not AmbientMemberRun or type(expected_parent) is not Association:
        raise TypeError("ambient member run and pinned parent association required")
    target = _prepare_target(
        frame, target_vertices_yz_m, target_fiber_id, target_material_id, excluded_material_ids
    )
    law_map = dict(law_index_by_material)
    times, initial = _initial_request(times_s, initial_temperature_C)
    spans = tuple(spans)
    mesh = run.mesh.meshes[member_key]
    pairs = tuple(_element_spans(mesh, spans))

    session = run.session
    with session._lock:
        snapshot = run.capture(point)
        if snapshot.association != expected_parent:
            raise ValueError("ambient parent association mismatch")
        member = next(m for m in snapshot.members if m.key == member_key)
        owned = _owned_stations(session, point, mesh, member, pairs, target["frame"])

    result = _review_member(
        mesh, member_key, expected_parent, times, initial, spans, target, law_map, owned
    )
    if run.capture(point).association != expected_parent:
        raise ValueError("ambient parent changed during thermal review")
    return result
