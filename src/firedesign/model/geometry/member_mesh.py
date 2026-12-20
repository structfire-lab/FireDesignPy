"""Build a straight-member reference mesh from physical stations in metres."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from math import dist, isfinite
from numbers import Real
from struct import pack

from .. import ModelGeometry, _logical_id


@dataclass(frozen=True, slots=True)
class MeshNode:
    """A physical joint or a mesh-specific interior node."""

    node_id: str
    station_m: float
    reference_position_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MeshElement:
    """An ordered interval between two mesh nodes."""

    element_id: str
    i_node_id: str
    j_node_id: str
    s_start_m: float
    s_end_m: float


@dataclass(frozen=True, slots=True)
class MemberMesh:
    """Immutable reference mesh for one physical member."""

    member_id: str
    member_revision: str
    mesh_revision: str
    length_m: float
    nodes: tuple[MeshNode, ...]
    elements: tuple[MeshElement, ...]

    def refined_stations_m(self, subdivisions: int) -> tuple[float, ...]:
        """Split each interval equally, retaining exact interior cuts for the next mesh.

        Only the geometric cuts are transferred. Element IDs, sections, point
        histories and temperature bindings must come from the rebuilt model.
        """
        if type(subdivisions) is not int or subdivisions < 1:
            raise ValueError("positive integer subdivisions required")
        stations = []
        for i, e in enumerate(self.elements):
            if i:
                stations.append(e.s_start_m)
            length = e.s_end_m - e.s_start_m
            for j in range(1, subdivisions):
                stations.append(e.s_start_m + length * (j / subdivisions))
        return _interior_stations_in_metres(stations, self.length_m)[1:-1]


def _interior_stations_in_metres(stations_m: Iterable[float], length_m: float) -> tuple[float, ...]:
    """Validate caller stations and add the reference-geometry boundaries."""
    values = tuple(stations_m)
    message = "interior stations must be finite real numbers in metres"
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError(message)
    try:
        interior = tuple(float(value) for value in values)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not all(map(isfinite, interior)):
        raise ValueError(message)
    if any(not 0.0 < station < length_m for station in interior):
        raise ValueError(f"interior stations must lie strictly inside (0, {length_m}) m")
    if any(start >= end for start, end in pairwise(interior)):
        raise ValueError("interior stations must be strictly increasing")
    return (0.0, *interior, length_m)


def build_member_mesh(
    model: ModelGeometry, member_key: str, stations_m: Iterable[float]
) -> MemberMesh:
    """Subdivide at interior stations; indexed model lookups avoid repeated linear scans."""
    try:
        member = model._member_by_key[member_key]
    except KeyError:
        raise KeyError(member_key) from None
    start = model._node_by_key[member.i_node_key].reference_position_m
    end = model._node_by_key[member.j_node_key].reference_position_m
    length_m = dist(start, end)
    if not isfinite(length_m) or length_m <= 0.0:
        raise ValueError(f"member {member_key!r} must have a finite positive reference length")
    stations = _interior_stations_in_metres(stations_m, length_m)

    member_id = model.member_id(member_key)
    i_node_id = model.node_id(member.i_node_key)
    j_node_id = model.node_id(member.j_node_key)
    member_revision = sha256(
        b"firedesign.member-reference/0.1\0"
        + bytes.fromhex(member_id)
        + bytes.fromhex(i_node_id)
        + bytes.fromhex(j_node_id)
        + pack("<6d", *start, *end)
    ).digest()
    revision = sha256(b"firedesign.member-mesh/0.1\0" + member_revision)
    for station in stations:
        revision.update(pack("<d", station))
    mesh_revision = revision.hexdigest()

    nodes = [MeshNode(i_node_id, 0.0, start)]
    for index, station in enumerate(stations[1:-1], start=1):
        fraction = station / length_m
        position = tuple(a + fraction * (b - a) for a, b in zip(start, end, strict=True))
        if not all(map(isfinite, position)):
            raise ValueError(f"station {station} m has non-finite reference coordinates")
        if position == nodes[-1].reference_position_m or position == end:
            raise ValueError(f"station {station} m collapses onto an adjacent reference node")
        node_id = _logical_id(mesh_revision, b"mesh-node", str(index)).hex()
        nodes.append(MeshNode(node_id, station, position))
    nodes.append(MeshNode(j_node_id, length_m, end))
    elements = tuple(
        MeshElement(
            _logical_id(mesh_revision, b"mesh-element", str(index)).hex(),
            left.node_id,
            right.node_id,
            left.station_m,
            right.station_m,
        )
        for index, (left, right) in enumerate(pairwise(nodes))
    )
    return MemberMesh(
        member_id, member_revision.hex(), mesh_revision, length_m, tuple(nodes), elements
    )
