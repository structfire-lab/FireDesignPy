"""Bind a pinned nodal TRI3 history to one accepted structural station."""

from dataclasses import dataclass
from math import isclose
from numbers import Integral

import numpy as np

from fireexchange import MemberFrame

from ..ambient import Association
from ..ambient.mesh import AmbientMemberRun
from ..thermal_transfer.member_temperature import SpanExposure, _ordered, _real
from ..structural_fire.preheat import _digest
from ..results.section_archive import _read_source
from ..thermal_transfer.tri3_temperature import Tri3Projection, prepare_tri3_projection


@dataclass(frozen=True, slots=True)
class NodalStationSource:
    """External assignment of a raw thermal file and exposure to a reference station."""

    member_revision: str
    mesh_revision: str
    element_id: str
    station_id: str
    station_m: float
    archive_sha256: str
    exposure: SpanExposure

    def __post_init__(self):
        for value in (
            self.member_revision,
            self.mesh_revision,
            self.element_id,
            self.archive_sha256,
        ):
            _digest(value)
        if not isinstance(self.station_id, str) or not self.station_id.strip():
            raise ValueError("source station ID required")
        if not isinstance(self.exposure, SpanExposure) or _real(self.station_m) < 0:
            raise ValueError("source exposure and nonnegative station coordinate required")
        object.__setattr__(self, "station_m", float(self.station_m))


@dataclass(frozen=True, slots=True)
class ProjectedStationPrecheck:
    ambient_parent: Association
    source: NodalStationSource
    projection: Tri3Projection
    section_revision: str
    fiber_ids: tuple[str, ...]
    source_fiber_ids: tuple[int, ...]
    times_s: tuple[float, ...]
    temperatures_C: tuple[tuple[float, ...], ...]


def _check_frame(mesh, segment, frame):
    if mesh.nodes[0].reference_position_m != tuple(frame.origin_m) or not all(
        isclose(a, b, rel_tol=0, abs_tol=1e-12)
        for a, b in zip(
            (x for row in segment.reference_axes for x in row), frame.basis.flat, strict=True
        )
    ):
        raise ValueError("thermal frame disagrees with the accepted member placement")


def _station_binding(session, point, segment, site):
    station = session.station(point, segment.element_id, site.index)
    if (
        station["element_id"] != segment.element_id
        or station["station_id"] != site.station_id
        or station["generation"] != point.generation
    ):
        raise ValueError("accepted station identity mismatch")
    return station


def _accepted_station(run, point, source, frame, expected_parent):
    session = run.session
    with session._lock:
        snapshot = run.capture(point)
        if snapshot.association != expected_parent:
            raise ValueError("ambient parent association mismatch")
        for member in snapshot.members:
            mesh = run.mesh.meshes[member.key]
            if (mesh.member_revision, mesh.mesh_revision) != (
                source.member_revision,
                source.mesh_revision,
            ):
                continue
            for segment in member.segments:
                if segment.element_id != source.element_id:
                    continue
                _check_frame(mesh, segment, frame)
                for site in segment.stations:
                    if (site.station_id, site.s_m) == (source.station_id, source.station_m):
                        return segment.section_revision, _station_binding(
                            session, point, segment, site
                        )
        raise ValueError("source assignment does not identify an accepted station")


def _structural_order(projection, station, law_index_by_material):
    cells = projection.fibers
    lookup = {f.fiber_id: i for i, f in enumerate(cells)}
    ids = tuple(station["source_fiber_id"])
    if set(lookup) != set(ids):
        raise ValueError("projected and accepted fiber IDs disagree")
    mapping = dict(law_index_by_material)
    if set(mapping) != {f.material_id for f in cells} or any(
        isinstance(x, bool) or not isinstance(x, Integral) or x < 0
        for pair in mapping.items()
        for x in pair
    ):
        raise ValueError("one structural law index per projected material required")
    order = tuple(lookup[i] for i in ids)
    for j, yz, area, law in zip(
        order,
        station["centroid_loc_yz_m"],
        station["area_m2"],
        station["material_index"],
        strict=True,
    ):
        cell = cells[j]
        if cell.centroid_yz_m != tuple(yz) or cell.area_m2 != area:
            raise ValueError("projected and accepted fiber geometry disagree")
        if mapping[cell.material_id] != law:
            raise ValueError("projected and accepted fiber materials disagree")
    return ids, order


def _initial_request(times_s, initial_temperature_C):
    times = _ordered(times_s)
    initial = _real(initial_temperature_C)
    if times[0] != 0 or initial < -273.15:
        raise ValueError("valid initial temperature and a requested ignition frame required")
    return times, initial


def _selected_temperatures(projection, raw, times, initial):
    history = projection.project(**raw)
    clock = {time: i for i, time in enumerate(history.time_s)}
    if any(time not in clock for time in times):
        raise ValueError("requested time missing from nodal field")
    if not np.all(raw["temperature_C"][clock[0]] == initial):
        raise ValueError("nodal ignition frame disagrees with declared ambient temperature")
    return history.temperature_C[[clock[t] for t in times]]


def precheck_projected_station(
    run: AmbientMemberRun,
    point,
    *,
    expected_parent: Association,
    source: NodalStationSource,
    archive_path,
    frame: MemberFrame,
    target_vertices_yz_m,
    target_fiber_id,
    target_material_id,
    excluded_material_ids,
    law_index_by_material,
    times_s,
    initial_temperature_C,
) -> ProjectedStationPrecheck:
    """Check raw archive bytes, integrate to polygonal fibers and match the accepted layout."""
    if type(run) is not AmbientMemberRun or type(expected_parent) is not Association:
        raise TypeError("ambient member run and pinned parent association required")
    if type(source) is not NodalStationSource or not isinstance(frame, MemberFrame):
        raise TypeError("nodal station assignment and member frame required")
    frame = MemberFrame(**frame.metadata())
    times, initial = _initial_request(times_s, initial_temperature_C)
    revision, station = _accepted_station(run, point, source, frame, expected_parent)
    raw = _read_source(archive_path, source.archive_sha256)
    mesh = {k: raw[k] for k in ("nodes_m", "triangles", "material_id")}
    projection = prepare_tri3_projection(
        **mesh,
        frame=frame,
        target_vertices_yz_m=target_vertices_yz_m,
        target_fiber_id=target_fiber_id,
        target_material_id=target_material_id,
        excluded_material_ids=excluded_material_ids,
    )
    ids, columns = _structural_order(projection, station, law_index_by_material)
    temperatures = tuple(
        map(tuple, _selected_temperatures(projection, raw, times, initial)[:, columns].tolist())
    )
    if run.capture(point).association != expected_parent:
        raise ValueError("ambient parent changed during thermal review")
    return ProjectedStationPrecheck(
        expected_parent,
        source,
        projection,
        revision,
        tuple(station["fiber_id"]),
        ids,
        times,
        temperatures,
    )
