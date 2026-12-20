"""Fixed packaged geometry authority for private R09/R10 Island preparation."""

from importlib.util import find_spec

import numpy as np


def require_island_dependencies():
    if any(find_spec(name) is None for name in ("shapely", "fireexchange")):
        raise ValueError("HT_FACET_R10_AUDIT_UNAVAILABLE")
    import shapely

    if not shapely.__version__.startswith("2.1.") or shapely.geos_version < (3, 9, 0):
        raise ValueError("HT_FACET_R10_AUDIT_UNAVAILABLE")


def island_receiver_sha256(
    mesh_sha256,
    rings,
    edge_ids,
    adiabatic_edge_ids,
    aperture_edge_index=None,
):
    from fireexchange.canonical import canonical_sha256

    payload = [
        mesh_sha256,
        [list(map(int, ring)) for ring in rings],
        list(edge_ids),
        list(adiabatic_edge_ids),
    ]
    if aperture_edge_index is not None:
        return canonical_sha256(
            "research.r09-r10-island-aperture-receiver/0.1", [*payload, aperture_edge_index]
        )
    return canonical_sha256("research.r09-r10-island-receiver/0.1", payload)


def audit_island_geometry(mesh, boundary, request):
    from . import geometry_admission as audit

    nodes = np.asarray(request.facet_node_ids)[:, 0]
    rings = tuple(np.split(nodes, np.cumsum(request.ring_sizes)[:-1]))
    owners = set(request.boundary_edge_ids)
    adiabatic = tuple(
        index
        for index, law in enumerate(boundary._edges)
        if index not in owners and law[2] == "disabled"
    )
    if request.receiver_sha256 != island_receiver_sha256(
        request.mesh_sha256,
        rings,
        request.boundary_edge_ids,
        adiabatic,
        request.aperture_edge_index,
    ):
        raise ValueError("CV_R10_ISLAND_RECEIVER_BINDING")
    group = audit.GroupSpec(rings, request.emissivity, request.h_conv_W_m2K)
    if request.aperture_edge_index is None:
        (row,), _, _ = audit.audit_closed_network(
            mesh,
            boundary,
            (group,),
            max_facets=64,
            adiabatic_edge_ids=adiabatic,
        )
    else:
        row = _audit_virtual_aperture(audit, mesh, boundary, group, request)
    actual_vertices = tuple(tuple(map(float, xy)) for xy in np.vstack(row[0]))
    if actual_vertices != request.vertices_m or tuple(row[4]) != request.boundary_edge_ids:
        raise ValueError("HT_FACET_R10_AUDIT_MISMATCH")


def _audit_virtual_aperture(audit, mesh, boundary, group, request):
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    lookup, solid = audit._mesh_partition(mesh, boundary)
    index = request.aperture_edge_index
    edge = request.facet_node_ids[index]
    virtual = LineString(mesh.node_loc_xy_m[list(edge)])
    if tuple(sorted(edge)) in lookup or virtual.intersection(solid).length > audit.LENGTH_TOL:
        raise ValueError("HT_FACET_R10_APERTURE_SOLID")
    # A local lookup sentinel lets the same R10 geometry audit include the virtual segment.
    # It never enters the mesh, edge ownership, or solid residual.
    row = audit._group_geometry(mesh, group, {**lookup, tuple(sorted(edge)): -1}, solid, 64)
    gas = row[2]
    physical = set(request.boundary_edge_ids) - {-1}
    exterior = [
        LineString(mesh.node_loc_xy_m[edge])
        for i, edge in enumerate(mesh.boundary_edge_nodes)
        if i not in physical
    ]
    combined = solid.union(gas)
    if combined.geom_type != "Polygon" or combined.interiors:
        raise ValueError("HT_FACET_R10_APERTURE_DOMAIN")
    if (
        unary_union([virtual, *exterior]).symmetric_difference(combined.boundary).length
        > audit.LENGTH_TOL
    ):
        raise ValueError("HT_FACET_R10_APERTURE_COVERAGE")
    return row
