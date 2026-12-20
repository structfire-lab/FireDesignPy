"""Immutable ambient M1 result views, without recomputing mechanics.

Origin: M1 reference mesh and FireStructPy FiberElementResponse/SectionResult3D.
Section signs are N, My, Mz (basis 1, z, -y); end forces are global wrenches.
"""

from dataclasses import dataclass

import numpy as np

from firestructpy.elements.fiber_corotational3d import (
    AmbientFiberElement3D,
    FiberElementResponse,
    FiberElementState,
)
from firestructpy.elements.connections.joint_spring3d import (
    JointSpring3D,
    JointSpringResponse,
    JointSpringState,
)
from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D, ReleasedFiberResponse3D
from firestructpy.materials.contracts import MaterialResult, MaterialState
from firestructpy.sections.fiber3d import SectionResult3D, SectionState3D
from firestructpy.solve.spatial.fiber_corotational3d import FiberStep3D
from firestructpy.solve.spatial.fiber_state_integrity3d import _release_publication

from ..ambient.adapter import AmbientModelInput


@dataclass(frozen=True, slots=True)
class FiberResult:
    fiber_id: str
    source_fiber_id: int
    centroid_loc_yz_m: tuple[float, float]
    area_m2: float
    material_index: int
    parameter_set_id: str
    temperature_C: float
    strain_total: float
    stress_Pa: float
    strain_plastic: float
    strain_plastic_accumulated: float


@dataclass(frozen=True, slots=True)
class StationResult:
    station_index: int
    xi: float
    weight: float
    s_m: float
    axial_force_N: float
    moment_y_Nm: float
    moment_z_Nm: float
    fibers: tuple[FiberResult, ...]


@dataclass(frozen=True, slots=True)
class ElementResult:
    element_id: str
    mesh_revision: str
    section_key: str
    i_node_id: str
    j_node_id: str
    s_start_m: float
    s_end_m: float
    reference_basis_rows: tuple[tuple[float, ...], ...]
    internal_force_N_Nm: tuple[float, ...]
    stations: tuple[StationResult, ...]
    release_rotation_rad: float | None = None


@dataclass(frozen=True, slots=True)
class MemberResult:
    member_key: str
    member_id: str
    elements: tuple[ElementResult, ...]


@dataclass(frozen=True, slots=True)
class MemberResultSnapshot:
    scope: str
    generation: int
    time_s: float
    members: tuple[MemberResult, ...]


def _require(condition):
    if not condition:
        raise ValueError("invalid ambient result lineage or point order")


def _fiber_rows(result, old, new):
    _require(
        type(result) is SectionResult3D
        and type(old) is SectionState3D
        and type(new) is SectionState3D
        and result.base_state is old
        and result.trial_state is new
        and old.section is new.section
    )
    layout = new.section.layout
    rows = [None] * len(layout.fiber_id)
    for index, (before, after, response) in enumerate(
        zip(old.blocks, new.blocks, result.material_response, strict=True)
    ):
        indices = np.flatnonzero(layout.material_index == index)
        _require(
            type(before) is MaterialState
            and type(after) is MaterialState
            and type(response) is MaterialResult
            and response.base_state is before
            and response.trial_state is after
            and np.array_equal(after.material_point_id, layout.source_fiber_id[indices])
            and np.array_equal(before.material_point_id, after.material_point_id)
            and np.array_equal(response.stress_Pa, result.stress_Pa[indices])
            and np.array_equal(after.field("strain_total"), result.strain_total[indices])
        )
        plastic = after.field("strain_plastic")
        accumulated = after.field("strain_plastic_accumulated")
        for local, position in enumerate(indices):
            rows[position] = FiberResult(
                layout.fiber_id[position],
                int(layout.source_fiber_id[position]),
                tuple(map(float, layout.centroid_loc_yz_m[position])),
                float(layout.area_m2[position]),
                index,
                after.parameter_set_id,
                float(after.temperature_C[local]),
                float(result.strain_total[position]),
                float(result.stress_Pa[position]),
                float(plastic[local]),
                float(accumulated[local]),
            )
    _require(all(row is not None for row in rows))
    return tuple(rows)


def capture_member_results(data: AmbientModelInput, step: FiberStep3D) -> MemberResultSnapshot:
    """Capture the latest committed ambient results, not a restart state.

    Adjacent Lobatto endpoints stay separate. The caller may retain the value
    snapshot after later advances, but may not query an obsolete engine step.
    """
    if type(data) is not AmbientModelInput or type(step) is not FiberStep3D:
        raise ValueError("ambient model and latest committed step required")
    _require(
        step.state is data.analysis.committed
        and step.state.generation == step.parent.generation + 1
    )
    by_id = {data.model.member_id(m.key): [] for m in data.model.members}
    beam_count = len(data.reference.element_origins)
    joint_count = 0 if data.connections is None else len(data.connections.joints)
    _require(
        len(data.members)
        == len(step.responses)
        == len(step.parent.histories)
        == len(step.state.histories)
        == beam_count + joint_count
    )
    for origin, member, response, old, new in zip(
        data.reference.element_origins,
        data.members[:beam_count],
        step.responses[:beam_count],
        step.parent.histories[:beam_count],
        step.state.histories[:beam_count],
        strict=True,
    ):
        element = member.element
        _require(type(response) in (FiberElementResponse, ReleasedFiberResponse3D))
        wrench = response.internal_force_N_Nm
        release_rad = None
        expected_i, expected_j = step.state.poses[member.i], step.state.poses[member.j]
        if type(element) is ReleasedFiberElement3D:
            _release_publication(member, old, new, response, (expected_i, expected_j))
            release_rad = new.b_rad
            element = element.element
            response, old, new = response.element_response, old.fiber, new.fiber
            expected_j = response.poses[1]  # Engine-validated physical release pose.
        _require(
            type(element) is AmbientFiberElement3D
            and type(response) is FiberElementResponse
            and type(old) is FiberElementState
            and type(new) is FiberElementState
            and old.element is element
            and new.element is element
            and response.base_state is old
            and response.trial_state is new
            and response.poses[0] is expected_i
            and response.poses[1] is expected_j
        )
        stations = []
        for index, ((xi, weight), result, before, after) in enumerate(
            zip(element.rule, response.section_results, old.stations, new.stations, strict=True)
        ):
            s_m = (
                origin.s_end_m
                if xi == 1.0
                else origin.s_start_m + xi * (origin.s_end_m - origin.s_start_m)
            )
            fibers = _fiber_rows(result, before, after)
            stations.append(
                StationResult(index, xi, weight, s_m, *map(float, result.force_basic), fibers)
            )
        by_id[origin.member_id].append(
            ElementResult(
                origin.element_id,
                origin.mesh_revision,
                origin.section_key,
                data.reference.node_ids[member.i],
                data.reference.node_ids[member.j],
                origin.s_start_m,
                origin.s_end_m,
                tuple(tuple(map(float, row)) for row in element.frame.basis_rows),
                tuple(map(float, wrench)),
                tuple(stations),
                release_rad,
            )
        )
    _require(step.state is data.analysis.committed)
    return MemberResultSnapshot(
        data.model.scope,
        step.state.generation,
        step.state.time_s,
        tuple(
            MemberResult(
                m.key, data.model.member_id(m.key), tuple(by_id[data.model.member_id(m.key)])
            )
            for m in data.model.members
        ),
    )


@dataclass(frozen=True, slots=True)
class JointResult:
    joint_key: str
    i_node_key: str
    j_node_key: str
    mode: str
    deformation: float
    force_or_moment: float
    plastic: float
    accumulated: float
    scalar_tangent: float


@dataclass(frozen=True, slots=True)
class ConnectionResultSnapshot:
    scope: str
    generation: int
    time_s: float
    joints: tuple[JointResult, ...]


def capture_connection_results(
    data: AmbientModelInput,
    step: FiberStep3D,
) -> ConnectionResultSnapshot:
    """Capture scalar joint history separately from beam sections.

    Mode determines units: translation m/N; rotation rad/N m.
    Link slave displacements are available from physical_results. Slave
    constraint actions are intentionally not reported as support reactions.
    """
    _require(type(data) is AmbientModelInput and type(step) is FiberStep3D)
    data.physical_results(step)  # Latest commit and response ownership check.
    beam_count = len(data.reference.element_origins)
    joints = () if data.connections is None else data.connections.joints
    rows = []
    for (key, spec), member, response, old, new in zip(
        joints,
        data.members[beam_count:],
        step.responses[beam_count:],
        step.parent.histories[beam_count:],
        step.state.histories[beam_count:],
        strict=True,
    ):
        _require(
            type(member.element) is JointSpring3D
            and type(old) is JointSpringState
            and type(new) is JointSpringState
            and type(response) is JointSpringResponse
            and old.element is member.element
            and new.element is member.element
            and response.base_state is old
            and response.trial_state is new
            and response.poses[0] is step.state.poses[member.i]
            and response.poses[1] is step.state.poses[member.j]
            and member.i == data.node_index(spec.i_node_key)
            and member.j == data.node_index(spec.j_node_key)
        )
        rows.append(
            JointResult(
                key,
                spec.i_node_key,
                spec.j_node_key,
                spec.spring.mode,
                new.deformation,
                response.force_or_moment,
                new.plastic,
                new.accumulated,
                response.scalar_tangent,
            )
        )
    _require(step.state is data.analysis.committed)
    return ConnectionResultSnapshot(
        data.model.scope, step.state.generation, step.state.time_s, tuple(rows)
    )
