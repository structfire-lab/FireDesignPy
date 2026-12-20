"""Accepted six-DOF results for straight logical members with explicit subdivision.

The logical joints keep their model keys for loads, links and supports. Mesh-only nodes
and all elements use the scoped IDs from member_mesh. Adjacent station limits are never
averaged. Station forces are stress integrals on the section axes, while end actions
are work-conjugate nodal vectors in the assembly convention.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from structdesignpy.core.element_inputs import real_array
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.elements.fiber_corotational import FiberCorotationalElement
from structdesignpy.elements.frame3d import ReferenceFrame3D
from structdesignpy.elements.stateful import (
    FiberBowingAdapter,
    FiberForceBasedAdapter,
    ForceBasedMemberLoad,
)
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.materials.plasticity import BilinearKinematicMaterial
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import fiber_kinematics, fiber_resultants
from structdesignpy.solvers.ambient_session import AmbientSession, AmbientStep
from structdesignpy.solvers.spatial_nonlinear import SpatialMember

from .. import Member, ModelGeometry, ReferenceNode
from ..ambient import Association, _associated_result, section_pin, spatial_model
from ..geometry.member_mesh import MemberMesh, build_member_mesh


@dataclass(frozen=True, slots=True)
class PlanarForceSpec:
    """One logical XY member. Affine actions are global N/m at the logical ends."""

    section: AmbientFiberSection
    section_revision: str
    force_scale_N: float
    station_count: int = 5
    pdelta: bool = False
    fixed: AffineReferenceForce | None = None
    reference: AffineReferenceForce | None = None

    def __post_init__(self):
        if type(self.section_revision) is not str or not self.section_revision.strip():
            raise ValueError("explicit section revision required")
        for load in (self.fixed, self.reference):
            if load is not None and (type(load) is not AffineReferenceForce or self.pdelta):
                raise ValueError("affine loads require linear geometry and typed actions")

    def segment(self, interval, endpoints, nodes, length_m):
        from structdesignpy.elements.fiber_force_based import ForceBasedFiberFrame2D

        start, end = endpoints
        if start[2] != end[2]:
            raise ValueError("force-based members require a common Z")
        element = ForceBasedFiberFrame2D(
            interval.element_id,
            start[:2],
            end[:2],
            self.section,
            self.force_scale_N,
            self.station_count,
        )

        def restrict(load):
            if load is None:
                return AffineReferenceForce((0, 0, 0), (0, 0, 0))
            a, b = np.array(load.start_N_m), np.array(load.end_N_m)

            def at(s):
                xi = s / length_m
                return (1 - xi) * a + xi * b

            return AffineReferenceForce(at(interval.s_start_m), at(interval.s_end_m))

        binding = None
        if self.fixed is not None or self.reference is not None:
            binding = ForceBasedMemberLoad(
                element,
                nodes,
                self.section_revision,
                restrict(self.fixed),
                restrict(self.reference),
            )
        return FiberForceBasedAdapter(element, self.pdelta, start[2], member_load=binding)


@dataclass(frozen=True, slots=True)
class FiberMemberSpec:
    """Prismatic section, torsional rigidity and optional local x-z plane vector."""

    section: AmbientFiberSection
    section_revision: str
    rigidity_Nm2: float
    station_count: int = 3
    vecxz: tuple | None = None

    def __post_init__(self):
        if type(self.section_revision) is not str or not self.section_revision.strip():
            raise ValueError("explicit section revision required")
        if self.vecxz is not None:
            object.__setattr__(self, "vecxz", tuple(real_array(self.vecxz, (3,))))


@dataclass(frozen=True, slots=True, init=False)
class AmbientMesh:
    """Explicit metre cuts per logical member. Supply () for an uncut member."""

    logical: ModelGeometry
    meshes: Mapping[str, MemberMesh]
    geometry: ModelGeometry

    def __init__(self, model: ModelGeometry, cuts_m):
        if type(model) is not ModelGeometry or not isinstance(cuts_m, Mapping):
            raise TypeError("model geometry and a mapping of interior stations required")
        cuts = dict(cuts_m)
        if not model.members or set(cuts) != {m.key for m in model.members}:
            raise ValueError("cuts must cover exactly the logical members")
        nodes = list(model.nodes)
        intervals = []
        meshes = {}
        for member in model.members:
            key = member.key
            mesh = build_member_mesh(model, key, cuts[key])
            meshes[key] = mesh
            ends = {
                mesh.nodes[0].node_id: member.i_node_key,
                mesh.nodes[-1].node_id: member.j_node_key,
            }
            nodes.extend(ReferenceNode(n.node_id, n.reference_position_m) for n in mesh.nodes[1:-1])
            for e in mesh.elements:
                intervals.append(
                    Member(
                        e.element_id,
                        ends.get(e.i_node_id, e.i_node_id),
                        ends.get(e.j_node_id, e.j_node_id),
                    )
                )
        object.__setattr__(self, "logical", model)
        object.__setattr__(self, "meshes", MappingProxyType(meshes))
        object.__setattr__(self, "geometry", ModelGeometry(model.scope, nodes, intervals))

    def force_based_members(self, specifications: Mapping[str, PlanarForceSpec]):
        """Split logical members and fixed/proportional loads at the same physical cuts."""
        specs = dict(specifications)
        if set(specs) != set(self.meshes) or any(
            type(s) is not PlanarForceSpec for s in specs.values()
        ):
            raise ValueError("one planar force specification per logical member required")
        members = []
        for key, mesh in self.meshes.items():
            spec = specs[key]
            for i, interval in enumerate(mesh.elements):
                segment = self.geometry._member_by_key[interval.element_id]
                nodes = (segment.i_node_key, segment.j_node_key)
                endpoints = tuple(n.reference_position_m for n in mesh.nodes[i : i + 2])
                adapter = spec.segment(interval, endpoints, nodes, mesh.length_m)
                members.append(
                    SpatialMember(
                        interval.element_id, nodes, adapter, section_revision=spec.section_revision
                    )
                )
        return tuple(members)

    def fiber_members(
        self, specifications: Mapping[str, FiberMemberSpec]
    ) -> tuple[SpatialMember, ...]:
        """Apply a single roll convention per member, including near-vertical chords."""
        specs = dict(specifications)
        if set(specs) != set(self.meshes) or any(
            type(spec) is not FiberMemberSpec for spec in specs.values()
        ):
            raise ValueError("one fiber specification per logical member required")
        members = []
        for key, mesh in self.meshes.items():
            spec = specs[key]
            start, end = mesh.nodes[0], mesh.nodes[-1]
            axes = ReferenceFrame3D.from_endpoints(
                start.reference_position_m, end.reference_position_m, spec.vecxz
            )
            for i, interval in enumerate(mesh.elements):
                segment = self.geometry._member_by_key[interval.element_id]
                frame = ReferenceFrame3D.from_endpoints(
                    mesh.nodes[i].reference_position_m,
                    mesh.nodes[i + 1].reference_position_m,
                    axes.basis_rows[2],
                )
                element = FiberCorotationalElement(
                    frame, spec.section, spec.rigidity_Nm2, spec.station_count
                )
                members.append(
                    SpatialMember(
                        interval.element_id,
                        (segment.i_node_key, segment.j_node_key),
                        element,
                        section_revision=spec.section_revision,
                    )
                )
        return tuple(members)


@dataclass(frozen=True, slots=True)
class SectionSample:
    """Accepted section resultants. XY shear excludes the geometric PDelta contribution."""

    station_id: str
    index: int
    xi: float
    s_m: float
    axial_N: float
    moment_y_Nm: float
    moment_z_Nm: float
    shear_y_N: float | None = None


@dataclass(frozen=True, slots=True)
class EndAction:
    """Forces followed by moments, expressed globally and on the initial element axes."""

    node: str
    global_force_N: tuple
    global_moment_Nm: tuple
    reference_force_N: tuple
    reference_moment_Nm: tuple


@dataclass(frozen=True, slots=True)
class SegmentResult:
    element_id: str
    section_revision: str
    basis: str
    reference_axes: tuple
    i: EndAction
    j: EndAction
    stations: tuple[SectionSample, ...]
    geometric_shear_N: float | None = None


@dataclass(frozen=True, slots=True)
class MemberResult:
    key: str
    member_id: str
    mesh_revision: str
    segments: tuple[SegmentResult, ...]

    @property
    def ends(self):
        """Exterior actions only. No summation over internal cut nodes."""
        return self.segments[0].i, self.segments[-1].j


@dataclass(frozen=True, slots=True)
class Reaction:
    node: str
    dof: str
    value: float
    unit: str


@dataclass(frozen=True, slots=True)
class NodeResult:
    """A physical joint has a scoped ID. Interior nodes use their mesh ID."""

    key: str
    logical_id: str | None
    reference_position_m: tuple
    displacement_m: tuple
    rotation_rows: tuple


@dataclass(frozen=True, slots=True)
class MemberSnapshot:
    run_id: str
    association: Association
    factor: float
    normalized_residual: float
    nodes: tuple[NodeResult, ...]
    members: tuple[MemberResult, ...]
    reactions: tuple[Reaction, ...]


def _section_forces(station):
    # These two ambient laws retain the total strain and, if applicable, plastic
    # strain. Recover elastic stress directly, without a trial or return mapping.
    section = station.section
    layout = section.layout
    stress = np.empty(len(layout.fiber_id))
    for law, block, indices in zip(
        section.laws, station.blocks, section._partitions(), strict=True
    ):
        strain = block.field("strain")
        if type(law) is BilinearKinematicMaterial:
            strain = strain - block.field("plastic")
        stress[indices] = law.E_Pa * strain
    matrix, _ = fiber_kinematics(layout, np.zeros(3))
    force, _ = fiber_resultants(layout, matrix, stress, None)
    return tuple(map(float, force))


def _end(node, vector, axes):
    force, moment = vector[:3], vector[3:]
    return EndAction(
        node,
        tuple(force),
        tuple(moment),
        tuple(map(float, axes @ force)),
        tuple(map(float, axes @ moment)),
    )


def _planar_segment(session, point, interval, row):
    data = session.force_based_member(point, interval.element_id)
    stations = data["stations"]
    if (
        data["generation"] != point.generation
        or data["factor"] != point.factor
        or data["element_id"] != row["element_id"]
        or data["nodes"] != row["nodes"]
        or data["section_revision"] != row["section_revision"]
        or data["end_action_basis"] != row["basis"]
        or data["end_actions_global"] != row["actions"]
        or [s["station_id"] for s in stations] != row["station_ids"]
    ):
        raise ValueError("accepted planar member mismatch")
    axes = np.asarray(data["local_axes_global"])
    samples = []
    for index, station in enumerate(stations):
        if (
            station["element_id"] != interval.element_id
            or station["station_index"] != index
            or station["generation"] != point.generation
        ):
            raise ValueError("accepted planar station mismatch")
        xi = station["xi"]
        start, end = interval.s_start_m, interval.s_end_m
        s_m = end if xi == 1 else start + (end - start) * xi
        samples.append(
            SectionSample(
                station["station_id"],
                index,
                xi,
                s_m,
                station["N_N"],
                0.0,
                station["M_Nm"],
                station["V_N"],
            )
        )
    return SegmentResult(
        interval.element_id,
        row["section_revision"],
        row["basis"],
        tuple(map(tuple, data["local_axes_global"])),
        _end(row["nodes"][0], row["actions"][:6], axes),
        _end(row["nodes"][1], row["actions"][6:], axes),
        tuple(samples),
        data["geometric_shear_N"],
    )


def _segment(session, point, interval, row):
    eid = interval.element_id
    actual = session._actual.state.material_history.elements[eid]
    definition = session._model._history_elements[eid]
    if type(definition) is FiberForceBasedAdapter:
        return _planar_segment(session, point, interval, row)
    if type(definition) is FiberBowingAdapter:
        definition = definition.element
    axes = definition.frame.basis
    samples = []
    for index, (station_id, state) in enumerate(
        zip(row["station_ids"], actual.stations, strict=True)
    ):
        binding = session.station(point, eid, index)
        if (
            binding["element_id"] != eid
            or binding["station_id"] != station_id
            or binding["generation"] != point.generation
            or state.generation != point.generation
        ):
            raise ValueError("accepted station mismatch")
        xi = binding["xi"]
        start, end = interval.s_start_m, interval.s_end_m
        s_m = end if xi == 1 else start + (end - start) * xi
        samples.append(SectionSample(station_id, index, xi, s_m, *_section_forces(state)))
    return SegmentResult(
        eid,
        row["section_revision"],
        row["basis"],
        definition.frame.basis_rows,
        _end(row["nodes"][0], row["actions"][:6], axes),
        _end(row["nodes"][1], row["actions"][6:], axes),
        tuple(samples),
    )


@dataclass(frozen=True, slots=True, init=False)
class AmbientMemberRun:
    """Bind an explicit mesh and its section pins before the first solver step.

    Use session.advance and the existing recorder for equilibrium and publication.
    capture reads only the current accepted generation of this run.
    """

    mesh: AmbientMesh
    session: AmbientSession
    run_id: str
    _pins: Mapping

    def __init__(
        self,
        mesh,
        members,
        supports,
        reference_loads,
        *,
        run_id,
        force_scale_N,
        length_scale_m,
        fixed_loads=(),
        links=(),
        planar_xy=False,
    ):
        if type(mesh) is not AmbientMesh:
            raise TypeError("AmbientMesh required")
        members = tuple(members)
        model = spatial_model(mesh.geometry, members, supports, links=links, planar_xy=planar_xy)
        session = AmbientSession(
            model,
            reference_loads,
            run_id=run_id,
            fixed_loads=fixed_loads,
            force_scale_N=force_scale_N,
            length_scale_m=length_scale_m,
        )
        pins = {}
        for member in members:
            element = member.element
            if type(element) is FiberBowingAdapter:
                element = element.element
            if member.section_revision is None:
                raise ValueError("explicit section revision required")
            if type(element) is not FiberForceBasedAdapter and any(
                type(law) not in (LinearElasticMaterial, BilinearKinematicMaterial)
                for law in element.section.laws
            ):
                raise ValueError("unsupported stress recovery law")
            pins[member.element_id] = (member.section_revision, section_pin(element))
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "session", session)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "_pins", MappingProxyType(pins))

    def capture(self, point: AmbientStep) -> MemberSnapshot:
        """Read forces under one lock, preserving NET actions and reduced reactions."""
        session = self.session
        with session._lock:
            receipt, body = _associated_result(
                self.mesh.geometry, session, point, run_id=self.run_id, expected_sections=self._pins
            )
            by_id = {row["element_id"]: row for row in body["members"]}
            members = []
            for key, mesh in self.mesh.meshes.items():
                pieces = tuple(
                    _segment(session, point, e, by_id[e.element_id]) for e in mesh.elements
                )
                members.append(MemberResult(key, mesh.member_id, mesh.mesh_revision, pieces))
            reactions = []
            field = "support_reactions" if "rigid_links" in body else "direct_support_reactions"
            for item in body[field]:
                coord = body["coordinates"][item["index"]]
                reactions.append(
                    Reaction(coord["node_id"], coord["dof"], item["value"], coord["units"][1])
                )
            ids = {n.key: self.mesh.logical.node_id(n.key) for n in self.mesh.logical.nodes}
            nodes = tuple(
                NodeResult(
                    n["node_id"],
                    ids.get(n["node_id"]),
                    tuple(n["reference_position_m"]),
                    tuple(n["displacement_m"]),
                    tuple(map(tuple, n["rotation_rows"])),
                )
                for n in body["nodes"]
            )
            return MemberSnapshot(
                self.run_id,
                receipt,
                point.factor,
                point.normalized_residual,
                nodes,
                tuple(members),
                tuple(reactions),
            )
