"""Packaged geometry-only R10 admission for the private R09 Island path.

The archived R10 checkpoint remains immutable. This module carries the mesh partition,
ring and geometry audit only. No visibility provider or transient driver is imported here.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .._edge_laws import _EdgeLawSet
from ..mesh import ThermalMesh
from .visibility import _cross

AREA_TOL = 1e-12
LENGTH_TOL = 1e-10


def require(condition, code):
    if not condition:
        raise ValueError(code)


def area_signed(p):
    return float(_cross(p, np.roll(p, -1, axis=0)).sum() / 2)


def ring_polygon(points, ccw):
    p = np.asarray(points, dtype=float)
    require(
        p.ndim == 2 and p.shape[1] == 2 and len(p) >= 3 and np.isfinite(p).all(), "R10_RING_SHAPE"
    )
    require(np.min(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)) >= 1e-8, "R10_RING_EDGE")
    poly = Polygon(p)
    require(poly.is_valid and poly.area > AREA_TOL, "R10_RING_INVALID")
    require((area_signed(p) > 0) == ccw, "R10_RING_ORIENTATION")
    return poly


@dataclass(frozen=True, eq=False)
class GroupSpec:
    """One CCW outer ring followed by zero or more CW obstacle rings."""

    ring_nodes: tuple
    emissivity: object
    h_conv_W_m2K: object


def _mesh_partition(mesh, boundary):
    """Require complete conforming exposed edges and a non-overlapping solid mesh."""
    require(type(mesh) is ThermalMesh and type(boundary) is _EdgeLawSet, "B4B_MESH_G1")
    xy_m = mesh.node_loc_xy_m
    triangles = mesh.tri_nodes
    edges = mesh.boundary_edge_nodes
    require(tuple(e[1] for e in boundary._edges) == tuple(map(tuple, edges)), "B4B_BINDING")
    require(len(np.unique(xy_m, axis=0)) == len(xy_m), "B4B_DUPLICATE_COORDINATES")
    counts = Counter(
        tuple(sorted((int(a), int(b))))
        for tri in triangles
        for a, b in zip(tri, np.roll(tri, -1), strict=True)
    )
    require(max(counts.values()) <= 2, "B4B_NONMANIFOLD")
    exposed = {edge for edge, count in counts.items() if count == 1}
    lookup = {tuple(sorted(edge)): i for i, edge in enumerate(edges.tolist())}
    require(set(lookup) == exposed and len(lookup) == len(edges), "B4B_COMPLETE_EDGES")
    polys = [Polygon(xy_m[tri]) for tri in triangles]
    require(all(poly.is_valid and poly.area > AREA_TOL for poly in polys), "B4B_TRIANGLE")
    require(
        np.all(
            _cross(
                xy_m[triangles[:, 1]] - xy_m[triangles[:, 0]],
                xy_m[triangles[:, 2]] - xy_m[triangles[:, 0]],
            )
            > 0
        ),
        "B4B_ORIENTATION",
    )
    solid = unary_union(polys)
    require(abs(sum(poly.area for poly in polys) - solid.area) <= AREA_TOL, "B4B_SOLID_OVERLAP")
    lines = [LineString(xy_m[list(edge)]) for edge in exposed]
    line_union = unary_union(lines)
    require(abs(sum(line.length for line in lines) - line_union.length) <= LENGTH_TOL, "B4B_SEAM")
    require(line_union.symmetric_difference(solid.boundary).length <= LENGTH_TOL, "B4B_SEAM")
    return lookup, solid


def _group_geometry(mesh, spec, lookup, solid, max_facets):
    require(type(spec) is GroupSpec and len(spec.ring_nodes) >= 1, "B4B_GROUP_SPEC")
    xy_m = mesh.node_loc_xy_m
    rings = []
    nodes = []
    for ring in spec.ring_nodes:
        rows = np.asarray(ring)
        require(
            rows.ndim == 1
            and rows.dtype.kind in "iu"
            and len(rows) >= 3
            and np.all((rows >= 0) & (rows < mesh.n_node))
            and len(np.unique(rows)) == len(rows),
            "B4B_RING_ROWS",
        )
        nodes.append(rows)
        rings.append(xy_m[rows])
    require(sum(map(len, nodes)) <= max_facets, "B4B_FACET_LIMIT")
    outer = ring_polygon(rings[0], True)
    holes = [ring_polygon(ring, False) for ring in rings[1:]]
    for i, hole in enumerate(holes):
        require(
            outer.contains(hole) and outer.boundary.distance(hole) > LENGTH_TOL,
            "B4B_ISLAND_OUTSIDE_TOUCH",
        )
        require(
            all(hole.distance(other) > LENGTH_TOL for other in holes[:i]),
            "B4B_ISLAND_OVERLAP_TOUCH",
        )
        require(hole.difference(solid).area <= AREA_TOL, "B4B_ISLAND_NOT_SOLID")
    gas = Polygon(rings[0], rings[1:])
    require(gas.is_valid and gas.area > AREA_TOL, "B4B_GAS")
    require(gas.intersection(solid).area <= AREA_TOL, "B4B_SOLID_IN_GAS")
    endpoints = np.concatenate([np.column_stack((r, np.roll(r, -1))) for r in nodes])
    try:
        edge_ids = np.array([lookup[tuple(sorted(e))] for e in endpoints.tolist()])
    except KeyError as error:
        raise ValueError("B4B_UNDECLARED_FACET") from error
    require(len(np.unique(edge_ids)) == len(edge_ids), "B4B_DUPLICATE_EDGE")
    gas_lines = unary_union([LineString(xy_m[e]) for e in endpoints])
    require(gas_lines.symmetric_difference(gas.boundary).length <= LENGTH_TOL, "B4B_GAS_BOUNDARY")
    eps = np.asarray(spec.emissivity)
    h = np.asarray(spec.h_conv_W_m2K)
    require(eps.dtype.kind in "fiu" and h.dtype.kind in "fiu", "B4B_COEFFICIENTS")
    require(
        eps.shape == h.shape == (len(endpoints),)
        and np.isfinite(eps).all()
        and np.isfinite(h).all()
        and np.all((eps > 0) & (eps <= 1))
        and np.all(h >= 0),
        "B4B_COEFFICIENTS",
    )
    return rings, nodes, gas, endpoints, edge_ids, eps.astype(float), h.astype(float)


def audit_closed_network(
    mesh, boundary, specs, *, max_facets, adiabatic_edge_ids=(), contact_specs=(), opening_specs=()
):
    """Return verified geometry and owners without preparing any radiation response."""
    require(type(max_facets) is int and max_facets in (64, 128, 256), "D3_ADMISSION_CAP")
    require(not contact_specs and not opening_specs, "B4B_CONTACT_OPENING_UNSUPPORTED")
    require(len(specs) > 0, "B4B_NO_GROUPS")
    lookup, solid = _mesh_partition(mesh, boundary)
    owners = [None] * mesh.n_edge
    disabled = {i for i, edge in enumerate(boundary._edges) if edge[2] == "disabled"}
    prepared = []
    gases = []
    for index, spec in enumerate(specs):
        row = _group_geometry(mesh, spec, lookup, solid, max_facets)
        gas, edge_ids = row[2], row[4]
        for edge_id in edge_ids:
            require(owners[edge_id] is None, "B4B_DUPLICATE_OWNERSHIP")
            require(edge_id in disabled, "B4B_G1_CONFLICT")
            owners[edge_id] = f"cavity:{index}"
        require(all(gas.distance(other) > LENGTH_TOL for other in gases), "B4B_GROUP_OVERLAP_TOUCH")
        gases.append(gas)
        prepared.append(row)
    for edge_id in adiabatic_edge_ids:
        require(
            type(edge_id) in (int, np.int32, np.int64) and 0 <= edge_id < mesh.n_edge,
            "B4B_ADIABATIC_ID",
        )
        require(owners[edge_id] is None and edge_id in disabled, "B4B_ADIABATIC_CONFLICT")
        owners[edge_id] = "adiabatic"
    require(all(owners[i] is not None for i in disabled), "B4B_UNCLAIMED_DISABLED")
    # Filling each admitted gas region must leave only exterior boundaries.
    domain = solid.union(unary_union(gases))
    require(domain.geom_type in ("Polygon", "MultiPolygon"), "B4B_DOMAIN")
    domains = [domain] if domain.geom_type == "Polygon" else list(domain.geoms)
    require(all(not polygon.interiors for polygon in domains), "B4B_UNDECLARED_HOLE")
    exterior = unary_union(
        [
            LineString(mesh.node_loc_xy_m[edge])
            for i, edge in enumerate(mesh.boundary_edge_nodes)
            if owners[i] is None or owners[i] == "adiabatic"
        ]
    )
    require(
        exterior.symmetric_difference(domain.boundary).length <= LENGTH_TOL, "B4B_EXTERNAL_BOUNDARY"
    )
    return prepared, tuple("g1" if owner is None else owner for owner in owners), gases
