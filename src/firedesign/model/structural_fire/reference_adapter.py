"""Prepare M1 straight-member meshes for the elastic D1-1 assembler."""

from collections.abc import Mapping
from dataclasses import dataclass

from firestructpy.elements.frame3d_reference import ElasticSection3D, ReferenceFrame3D, vector3
from firestructpy.solve.frame3d_reference import ReferenceMember

from .. import ModelGeometry
from ..geometry.member_mesh import build_member_mesh

MIN_ELEMENT_LENGTH_RATIO = 1e-6


@dataclass(frozen=True, slots=True)
class MemberInput:
    """Explicit section, orientation and interior stations for one physical member."""

    section_key: str
    vecxz: tuple[float, float, float]
    interior_stations_m: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ElementOrigin:
    """Model identity for one row of the engine member sequence."""

    member_id: str
    mesh_revision: str
    section_key: str
    element_id: str
    s_start_m: float
    s_end_m: float


@dataclass(frozen=True, slots=True)
class ReferenceAssemblyInput:
    """Inputs and matching positional provenance for assemble_reference."""

    node_ids: tuple[str, ...]
    nodes_m: tuple[tuple[float, float, float], ...]
    members: tuple[ReferenceMember, ...]
    frames: tuple[ReferenceFrame3D, ...]
    element_origins: tuple[ElementOrigin, ...]


def _require_element_length(length_m: float, member_length_m: float, element_id: str) -> None:
    if length_m / member_length_m < MIN_ELEMENT_LENGTH_RATIO:
        raise ValueError(f"element {element_id} is below the minimum length ratio 1e-6")


def prepare_reference_assembly(
    model: ModelGeometry,
    assignments: Mapping[str, MemberInput],
    sections: Mapping[str, ElasticSection3D],
) -> ReferenceAssemblyInput:
    """Build validated engine input using the current model's reference geometry.

    Every reference node must participate in at least one physical member.
    Auxiliary or drafting points are rejected by key before solver input is built.
    """
    return _prepare_reference_assembly(model, assignments, sections, frozenset())


def _prepare_reference_assembly(model, assignments, sections, auxiliary_keys):
    """Internal connection-aware mesh assembly; validated auxiliary keys only."""
    member_keys = {member.key for member in model.members}
    if not member_keys:
        raise ValueError("at least one physical member is required")

    connected_node_keys = {
        node_key for member in model.members for node_key in (member.i_node_key, member.j_node_key)
    }
    isolated_node_keys = sorted(
        node.key
        for node in model.nodes
        if node.key not in connected_node_keys and node.key not in auxiliary_keys
    )
    if isolated_node_keys:
        names = ", ".join(repr(key) for key in isolated_node_keys)
        raise ValueError(f"isolated reference node(s) are not allowed: {names}")

    if assignments.keys() != member_keys:
        missing = member_keys - assignments.keys()
        foreign = assignments.keys() - member_keys
        raise ValueError(
            f"member assignments differ: missing={sorted(missing)}, foreign={sorted(foreign)}"
        )

    positions = {model.node_id(node.key): node.reference_position_m for node in model.nodes}
    engine_members = []
    frames = []
    origins = []
    node_indices = {node_id: index for index, node_id in enumerate(positions)}
    for member in model.members:
        assignment = assignments[member.key]
        try:
            section = sections[assignment.section_key]
        except KeyError as exc:
            raise ValueError(f"unknown section {assignment.section_key!r}") from exc
        if not isinstance(section, ElasticSection3D):
            raise TypeError(f"section {assignment.section_key!r} must be ElasticSection3D")
        if assignment.vecxz is None:
            raise ValueError(f"member {member.key!r} requires an explicit vecxz")
        vecxz = tuple(float(component) for component in vector3(assignment.vecxz))
        mesh = build_member_mesh(model, member.key, assignment.interior_stations_m)
        for node in mesh.nodes[1:-1]:
            node_indices[node.node_id] = len(positions)
            positions[node.node_id] = node.reference_position_m
        for element in mesh.elements:
            station_length_m = element.s_end_m - element.s_start_m
            _require_element_length(station_length_m, mesh.length_m, element.element_id)
            frame = ReferenceFrame3D.from_endpoints(
                positions[element.i_node_id], positions[element.j_node_id], vecxz=vecxz
            )
            _require_element_length(frame.length_m, mesh.length_m, element.element_id)
            frames.append(frame)
            engine_members.append(
                ReferenceMember(
                    i=node_indices[element.i_node_id],
                    j=node_indices[element.j_node_id],
                    section=section,
                    vecxz=vecxz,
                )
            )
            origins.append(
                ElementOrigin(
                    mesh.member_id,
                    mesh.mesh_revision,
                    assignment.section_key,
                    element.element_id,
                    element.s_start_m,
                    element.s_end_m,
                )
            )
    return ReferenceAssemblyInput(
        tuple(positions),
        tuple(positions.values()),
        tuple(engine_members),
        tuple(frames),
        tuple(origins),
    )
