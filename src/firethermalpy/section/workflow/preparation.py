"""Private fixed-section preparation on the packaged R09 and R10 paths.

The coordinate union is used for geometry only.
Thermal degrees of freedom on opposite contact faces remain distinct until R09 ties them.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .._edge_laws import _EdgeLawSet
from ..cavity.visibility import _MAX_EDGE
from ..facets.step_session import _FacetStepSession
from ..facets.transient import _FacetTransientReview
from ..mesh import ThermalMesh

type Edge = tuple[int, int]


@dataclass(frozen=True)
class Boundaries:
    exterior: tuple[Edge, ...]
    cavities: tuple[tuple[Edge, ...], ...]
    interfaces: tuple[tuple[Edge, Edge], ...]


@dataclass(frozen=True)
class Contact:
    first: Edge
    second: Edge
    # None specifies perfect contact and zero specifies a finite law with no heat flow.
    conductance_W_m2K: float | None


def _key(edge):
    a = np.asarray(edge)
    if a.dtype.kind not in "iu" or a.shape != (2,):
        raise ValueError("invalid physical edge")
    return tuple(sorted(map(int, a)))


def _incidence(triangles):
    uses = defaultdict(list)
    for row, (a, b, c) in enumerate(triangles.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            uses[tuple(sorted((u, v)))].append((row, u, v))
    if any(len(v) > 2 or (len(v) == 2 and v[0][1:] == v[1][1:]) for v in uses.values()):
        raise ValueError("inconsistent triangle incidence")
    return uses


def _laws(edges, values, end_s):
    records = []
    for number, edge in enumerate(edges):
        kind, parameters = values.get(_key(edge), ("disabled", {}))
        records.append(
            dict(id=f"e{number}", nodes=list(map(int, edge)), kind=kind, parameters=parameters)
        )
    return _EdgeLawSet(records, (0.0, end_s))


def _discover(mesh):
    try:
        from ..cavity.geometry_admission import _mesh_partition
    except ImportError as exc:
        raise ValueError("automatic discovery requires cavity-geometry") from exc

    xy, ids = np.unique(mesh.node_loc_xy_m, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    physical = _incidence(mesh.tri_nodes)
    projected = ids[mesh.tri_nodes]
    incidence = _incidence(projected)
    exposed = sorted(edge for edge, use in incidence.items() if len(use) == 1)
    geometry = ThermalMesh(xy, projected, mesh.tri_material_id, np.asarray(exposed).reshape(-1, 2))
    _, solid = _mesh_partition(geometry, _laws(exposed, {}, 1.0))
    if solid.geom_type != "Polygon" or not solid.is_valid:
        raise ValueError("one connected section required")
    faces = defaultdict(list)
    for edge, use in physical.items():
        if len(use) == 1:
            faces[_key(ids[list(edge)])].append(edge)

    # Audit both traces before constructing the physical boundary law set.
    interfaces = []
    for edge, traces in faces.items():
        if len(traces) == 2:
            if set(traces[0]) & set(traces[1]):
                raise ValueError("partly shared contact trace")
            interfaces.append(tuple(sorted(traces)))
        elif len(incidence[edge]) != 1:
            raise ValueError("unmatched contact edge")
    index = {tuple(point): i for i, point in enumerate(xy)}

    def cycle(ring):
        # Order the gas region counterclockwise and start at its least xy vertex.
        nodes = [index[point] for point in ring.coords[:-1]]
        if not ring.is_ccw:
            nodes.reverse()
        k = nodes.index(min(nodes))
        nodes = nodes[k:] + nodes[: k + 1]
        result = []
        for u, v in pairwise(nodes):
            first, second = faces[_key((u, v))][0]
            result.append((first, second) if ids[first] == u else (second, first))
        return tuple(result)

    exterior = cycle(solid.exterior)
    cavities = tuple(sorted((cycle(r) for r in solid.interiors), key=lambda ring: ids[ring[0][0]]))
    if sum(map(len, cavities)) > _MAX_EDGE:
        raise ValueError("total closed facet limit")
    if {_key(e) for loop in (exterior, *cavities) for e in loop} != {
        traces[0] for traces in faces.values() if len(traces) == 1
    }:
        raise ValueError("incomplete boundary coverage")
    material = {
        edge: int(mesh.tri_material_id[use[0][0]])
        for edge, use in physical.items()
        if len(use) == 1
    }
    return Boundaries(exterior, cavities, tuple(sorted(interfaces))), material


def discover(mesh):
    """Identify all geometric traces from TRI3, independent of the selected G1 rows."""
    return _discover(mesh)[0]


def prepare_section(mesh, materials, *, external, surfaces, contacts=(), end_s):
    """Require explicit exterior law rows, including insulation, and every contact pair.

    External triples contain a node pair, a G1 law name and a parameter dictionary.
    Surfaces map each cavity-facing solid material ID to (emissivity, h_conv_W_m2K).
    """
    owned = ThermalMesh(
        mesh.node_loc_xy_m, mesh.tri_nodes, mesh.tri_material_id, mesh.boundary_edge_nodes
    )
    boundaries, material = _discover(owned)
    if set(materials) != set(owned.tri_material_id.tolist()):
        raise ValueError("solid material coverage")
    laws = {}
    for edge, kind, params in external:
        key = _key(edge)
        if key in laws:
            raise ValueError("duplicate exterior claim")
        laws[key] = (kind, params)
    if set(laws) != {_key(e) for e in boundaries.exterior}:
        raise ValueError("exterior coverage or internal conflict")
    edges = sorted(material)
    row = {edge: i for i, edge in enumerate(edges)}
    physical = ThermalMesh(
        owned.node_loc_xy_m, owned.tri_nodes, owned.tri_material_id, np.array(edges)
    )
    boundary = _laws(edges, laws, end_s)
    finite, perfect = [], []
    remaining = set(boundaries.interfaces)
    for contact in contacts:
        a, b = _key(contact.first), _key(contact.second)
        pair = tuple(sorted((a, b)))
        if pair not in remaining:
            raise ValueError("duplicate or foreign contact pair")
        remaining.remove(pair)
        if contact.conductance_W_m2K is None:
            perfect.append(([row[a]], [row[b]]))
        else:
            finite.append(([row[a]], [row[b]], contact.conductance_W_m2K))
    if remaining:
        raise ValueError("undeclared contact")
    rings = boundaries.cavities
    required = {material[_key(e)] for ring in rings for e in ring}
    if set(surfaces) != required:
        raise ValueError("cavity material coverage")
    epsilon, convection = [], []
    for ring in rings:
        coefficients = np.asarray([surfaces[material[_key(e)]] for e in ring])
        if coefficients.shape != (len(ring), 2) or coefficients.dtype.kind not in "fiu":
            raise ValueError("expected emissivity and convection coefficient")
        epsilon.append(coefficients[:, 0])
        convection.append(coefficients[:, 1])
    return _FacetTransientReview(
        physical, materials, boundary, list(rings), epsilon, convection, finite, perfect
    )


def start_session(review, initial_C):
    """Only the existing accepted-step owner may publish a state or change the clock."""
    return _FacetStepSession(review, review.restrict_initial(initial_C))
