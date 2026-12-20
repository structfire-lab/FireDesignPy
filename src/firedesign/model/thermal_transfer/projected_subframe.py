"""Verify projected thermal fields on a complete accepted frame."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from numpy.typing import ArrayLike

from fireexchange import MemberFrame

from ..ambient import Association
from ..ambient.mesh import AmbientMemberRun
from ..thermal_transfer.projected_member import (
    ProjectedMemberPrecheck,
    ProjectedMemberStation,
    ProjectedSpan,
    _element_spans,
    _owned_stations,
    _prepare_target,
    _review_member,
)
from ..thermal_transfer.projected_station import _initial_request


@dataclass(frozen=True, slots=True)
class ProjectedMemberInput:
    """Independently specified nodal exposure and triangular section for a member."""

    member_key: str
    frame: MemberFrame
    spans: tuple[ProjectedSpan, ...]
    target_vertices_yz_m: ArrayLike
    target_fiber_id: ArrayLike
    target_material_id: ArrayLike
    excluded_material_ids: Iterable[int]
    law_index_by_material: Mapping[int, int]


@dataclass(frozen=True, slots=True)
class ProjectedFrameLimit:
    member_key: str
    station: ProjectedMemberStation


@dataclass(frozen=True, slots=True)
class ProjectedSubframePrecheck:
    run_id: str
    ambient_parent: Association
    reference_node_sha256: str
    times_s: tuple[float, ...]
    initial_temperature_C: float
    members: tuple[ProjectedMemberPrecheck, ...]

    def ends_at(self, node_id: str) -> tuple[ProjectedFrameLimit, ...]:
        """Keep every incident element limit, with its owning member."""
        limits = tuple(
            ProjectedFrameLimit(member.member_key, station)
            for member in self.members
            for station in member.stations
            if station.node_id == node_id and station.end is not None
        )
        if not limits:
            raise KeyError(node_id)
        return limits


def precheck_projected_subframe(
    run: AmbientMemberRun,
    point,
    inputs: Iterable[ProjectedMemberInput],
    *,
    expected_parent: Association,
    times_s,
    initial_temperature_C,
) -> ProjectedSubframePrecheck:
    """Read all station owners at the same accepted root and verify every member field."""
    snapshot, plans, times, initial = _projection_plans(
        run, point, inputs, expected_parent, times_s, initial_temperature_C
    )
    members = tuple(
        _review_member(mesh, key, expected_parent, times, initial, spans, target, law_map, owned)
        for mesh, key, spans, target, law_map, owned in plans
    )
    if run.capture(point).association != expected_parent:
        raise ValueError("ambient parent changed during thermal review")
    return ProjectedSubframePrecheck(
        run.run_id,
        snapshot.association,
        run.mesh.logical.reference_node_digest,
        times,
        initial,
        members,
    )


def _projection_plans(run, point, inputs, expected_parent, times_s, initial_temperature_C):
    """Snapshot one complete accepted roster before reading any donor archive."""
    if type(run) is not AmbientMemberRun or type(expected_parent) is not Association:
        raise TypeError("ambient member run and pinned parent association required")
    times, initial = _initial_request(times_s, initial_temperature_C)
    prepared = {}
    for spec in inputs:
        if (
            type(spec) is not ProjectedMemberInput
            or type(spec.member_key) is not str
            or spec.member_key in prepared
        ):
            raise ValueError("one projected input per member required")
        target = _prepare_target(
            spec.frame,
            spec.target_vertices_yz_m,
            spec.target_fiber_id,
            spec.target_material_id,
            spec.excluded_material_ids,
        )
        prepared[spec.member_key] = tuple(spec.spans), target, dict(spec.law_index_by_material)
    if set(prepared) != set(run.mesh.meshes):
        raise ValueError("projected inputs must cover exactly the run members")

    session = run.session
    with session._lock:
        snapshot = run.capture(point)
        if snapshot.association != expected_parent:
            raise ValueError("ambient parent association mismatch")
        plans = []
        for member in snapshot.members:
            key = member.key
            mesh = run.mesh.meshes[key]
            spans, target, law_map = prepared[key]
            pairs = tuple(_element_spans(mesh, spans))
            owned = _owned_stations(session, point, mesh, member, pairs, target["frame"])
            plans.append((mesh, key, spans, target, law_map, owned))
    return snapshot, plans, times, initial
