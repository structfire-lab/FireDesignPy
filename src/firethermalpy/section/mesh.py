"""Validated two-dimensional thermal section mesh and sparse assembly indices."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .elements.t3 import t3_geometry


def _finite(*arrays: object) -> bool:
    return all(np.isfinite(np.asarray(value)).all() for value in arrays)


class ThermalMesh:
    """Validated section mesh for ThermalT3 (three-node triangles).

    ``node_loc_xy_m`` is ``(n_node, 2)``; ``tri_nodes`` is ``(n_elem, 3)``;
    ``tri_material_id`` is ``(n_elem,)``; ``boundary_edge_nodes`` is ``(n_edge, 2)``.
    ``n_edge`` counts only declared boundary edges.
    """

    def __init__(self, node_loc_xy_m=None, tri_nodes=None, tri_material_id=None,
                 boundary_edge_nodes=None, **legacy):
        if "nodes_m" in legacy:
            if node_loc_xy_m is not None:
                raise TypeError("both node_loc_xy_m and legacy nodes_m were supplied")
            node_loc_xy_m = legacy.pop("nodes_m")
        if "triangles" in legacy:
            if tri_nodes is not None:
                raise TypeError("both tri_nodes and legacy triangles were supplied")
            tri_nodes = legacy.pop("triangles")
        if "material_ids" in legacy:
            if tri_material_id is not None:
                raise TypeError("both tri_material_id and legacy material_ids were supplied")
            tri_material_id = legacy.pop("material_ids")
        if "edges" in legacy:
            if boundary_edge_nodes is not None:
                raise TypeError("both boundary_edge_nodes and legacy edges were supplied")
            boundary_edge_nodes = legacy.pop("edges")
        if legacy:
            raise TypeError(f"unexpected ThermalMesh keyword(s): {', '.join(sorted(legacy))}")
        if any(value is None for value in
               (node_loc_xy_m, tri_nodes, tri_material_id, boundary_edge_nodes)):
            raise TypeError("ThermalMesh requires node, triangle, material and boundary arrays")

        node_coordinates = np.array(node_loc_xy_m, dtype=float, copy=True)
        tri_raw, material_raw, edge_raw = (
            np.asarray(value) for value in (tri_nodes, tri_material_id, boundary_edge_nodes)
        )
        if any(value.dtype.kind not in "iu" for value in (tri_raw, material_raw, edge_raw)):
            raise ValueError("triangles, material ids and edges must be integer arrays")
        connectivity = tri_raw.astype(np.int64, copy=True)
        material_ids = material_raw.astype(np.int64, copy=True)
        boundary_edges = edge_raw.astype(np.int64, copy=True)
        n_node = len(node_coordinates)
        if (node_coordinates.ndim != 2 or node_coordinates.shape[1] != 2
                or not _finite(node_coordinates)):
            raise ValueError("node coordinates must be a finite (n_node, 2) array")
        if connectivity.ndim != 2 or connectivity.shape[1] != 3 or len(connectivity) == 0:
            raise ValueError("tri_nodes must be a non-empty (n_elem, 3) array")
        if material_ids.shape != (len(connectivity),):
            raise ValueError("one material id per triangle is required")
        if boundary_edges.ndim != 2 or boundary_edges.shape[1] != 2:
            raise ValueError("boundary_edge_nodes must be an (n_edge, 2) array")
        indices = np.concatenate((connectivity.ravel(), boundary_edges.ravel()))
        if indices.size and (indices.min() < 0 or indices.max() >= n_node):
            raise ValueError("connectivity refers to a node that does not exist")
        if np.unique(connectivity).size != n_node:
            raise ValueError("every node must belong to a triangle")
        if len({frozenset(row) for row in connectivity.tolist()}) != len(connectivity):
            raise ValueError("duplicate triangle")

        tri_area_m2, tri_conduction_geometry = t3_geometry(node_coordinates, connectivity)
        edge_use = Counter(
            tuple(sorted(pair))
            for row in connectivity.tolist()
            for pair in ((row[0], row[1]), (row[1], row[2]), (row[2], row[0]))
        )
        if max(edge_use.values()) > 2:
            raise ValueError("an edge is shared by more than two triangles")
        outer_edges = {edge for edge, count in edge_use.items() if count == 1}
        selected_edges = [tuple(sorted(edge)) for edge in boundary_edges.tolist()]
        if (len(set(selected_edges)) != len(selected_edges)
                or not set(selected_edges) <= outer_edges):
            raise ValueError("boundary edges must be distinct outer edges")

        self.node_loc_xy_m = node_coordinates
        self.tri_nodes = connectivity
        self.tri_material_id = material_ids
        self.boundary_edge_nodes = boundary_edges
        self.n_node = n_node
        self.n_elem = len(connectivity)
        self.n_edge = len(boundary_edges)
        self.tri_area_m2 = tri_area_m2
        self.tri_conduction_geometry = tri_conduction_geometry
        self.edge_length_m = np.linalg.norm(
            node_coordinates[boundary_edges[:, 0]] - node_coordinates[boundary_edges[:, 1]], axis=1
        )
        self.tri_coo_row = np.repeat(connectivity, 3, axis=1).ravel()
        self.tri_coo_col = np.tile(connectivity, (1, 3)).ravel()
        self.edge_coo_row = np.repeat(boundary_edges, 2, axis=1).ravel()
        self.edge_coo_col = np.tile(boundary_edges, (1, 2)).ravel()

    # Transitional read-only attribute aliases. New code uses the revision-3 names above.
    node_xy_m = property(lambda self: self.node_loc_xy_m)
    tri_material = property(lambda self: self.tri_material_id)
    boundary_edges = property(lambda self: self.boundary_edge_nodes)
    tri_conduction = property(lambda self: self.tri_conduction_geometry)
    xy = property(lambda self: self.node_loc_xy_m)
    c = property(lambda self: self.tri_nodes)
    m = property(lambda self: self.tri_material_id)
    bn = property(lambda self: self.boundary_edge_nodes)
    n = property(lambda self: self.n_node)
    area = property(lambda self: self.tri_area_m2)
    ke = property(lambda self: self.tri_conduction_geometry)
    L = property(lambda self: self.edge_length_m)
    er = property(lambda self: self.tri_coo_row)
    ec = property(lambda self: self.tri_coo_col)
    br = property(lambda self: self.edge_coo_row)
    bc = property(lambda self: self.edge_coo_col)
