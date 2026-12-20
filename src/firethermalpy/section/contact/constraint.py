"""Exact equal-temperature reduction for coincident matching and nested partitions.

Origin: Independent linear constraint elimination of the weak form.
R_reduced = P.T R and K_reduced = P.T K P, with P mapping reduced to full nodes.
No penalty conductance or production solver integration.
Nested nonmatching P1 traces use explicit coarse master and fine slave partitions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .._edge_laws import _EdgeLawSet
from ..cavity.assembly import _readonly
from ..mesh import ThermalMesh
from .interface import prepare_contact_interface


def _tie_tolerance_m(points_m: np.ndarray) -> float:
    """1e-10 times max axis extent of master support, not absolute location."""
    extent_m = float(np.ptp(points_m, axis=0).max())
    if not np.isfinite(extent_m) or extent_m <= 0.:
        raise ValueError("HT_TIE_DEGENERATE_SUPPORT")
    tolerance_m = 1e-10 * extent_m
    if tolerance_m <= 0.:
        raise ValueError("HT_TIE_DEGENERATE_SUPPORT")
    return tolerance_m


@dataclass(frozen=True, slots=True, eq=False)
class _ContactConstraint:
    """Int64 full-node to reduced-row map and dimensionless CSR prolongation."""

    reduced_node_ids: np.ndarray
    prolongation: csr_matrix
    boundary_edge_ids: np.ndarray


def prepare_matching_contact_constraint(
    mesh: ThermalMesh, boundary: _EdgeLawSet,
    contact_pairs: list[tuple[ArrayLike, ArrayLike]], *,
    occupied_edge_ids: ArrayLike,
) -> _ContactConstraint:
    """Constrain matching coincident partitions, with no finite contact on the same rows.

    P shape is (n_node,n_reduced), float64 CSR. All IDs are zero-based row indices.
    Each pair uses two integer declared edge vectors. Coordinates local xy m.
    Knot distance uses 1e-10 times maximum master-axis extent in m.
    Finite-contact admission rejects unresolved segments before matching.
    Reject nonmatching partitions rather than silently merging or penalizing them.
    """
    occupied = np.asarray(occupied_edge_ids)
    if (occupied.ndim != 1 or occupied.dtype.kind not in 'iu' or np.any(occupied < 0)
            or np.any(occupied >= mesh.n_edge)):
        raise ValueError('HT_TIE_OCCUPIED_EDGE_ROWS')
    claimed = set(occupied.tolist())
    parent = np.arange(mesh.n_node)
    tied_edges = []

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    for side_a, side_b in contact_pairs:
        checked = prepare_contact_interface(mesh, boundary, side_a, side_b, 0.)
        edge_ids = np.r_[checked.side_a_edge_ids, checked.side_b_edge_ids]
        if claimed.intersection(edge_ids.tolist()):
            raise ValueError('HT_TIE_DUPLICATE_OWNERSHIP')
        claimed.update(edge_ids.tolist())
        tied_edges.extend(edge_ids.tolist())
        nodes_a = checked.side_a_node_ids
        nodes_b = np.unique(mesh.boundary_edge_nodes[checked.side_b_edge_ids])
        points_a_m = mesh.node_loc_xy_m[nodes_a]
        points_b_m = mesh.node_loc_xy_m[nodes_b]
        tolerance_m = _tie_tolerance_m(points_a_m)
        distance_m = np.linalg.norm(points_a_m[:, None]-points_b_m[None, :], axis=2)
        matched = distance_m <= tolerance_m
        if not (np.all(matched.sum(axis=0) == 1) and np.all(matched.sum(axis=1) == 1)):
            raise ValueError('HT_TIE_NONMATCHING_PARTITION')
        for first, second in zip(nodes_a, nodes_b[np.argmax(matched, axis=1)], strict=True):
            parent[root(second)] = root(first)
    _, reduced_node_ids = np.unique([root(index) for index in range(mesh.n_node)],
                                     return_inverse=True)
    prolongation = csr_matrix((np.ones(mesh.n_node), (np.arange(mesh.n_node), reduced_node_ids)),
                              shape=(mesh.n_node, int(reduced_node_ids.max())+1))
    return _ContactConstraint(_readonly(reduced_node_ids), prolongation,
                              _readonly(np.array(tied_edges,dtype=np.int64)))


@dataclass(frozen=True, slots=True, eq=False)
class _InterpolatedContactConstraint:
    """Independent full rows and dimensionless CSR prolongation for nested traces."""

    independent_node_ids: np.ndarray
    prolongation: csr_matrix
    boundary_edge_ids: np.ndarray


def prepare_nested_contact_constraint(
    mesh: ThermalMesh, boundary: _EdgeLawSet,
    matching_pairs: list[tuple[ArrayLike, ArrayLike]],
    nested_pairs: list[tuple[ArrayLike, ArrayLike]], *,
    occupied_edge_ids: ArrayLike,
) -> _InterpolatedContactConstraint:
    """Strong P1 trace equality on coincident nested straight partitions.

    Each nested pair is ordered (master edge rows, slave edge rows).
    Every master knot must occur on the slave trace.
    Knot matching uses Euclidean distance with 1e-10 times max master-axis extent.
    Segments at or below that resolution are rejected, not merged.
    Junctions involving interpolated constraints are rejected, not silently resolved.
    All geometric admission is delegated to the existing contact interface check.
    """
    matching = prepare_matching_contact_constraint(
        mesh, boundary, matching_pairs, occupied_edge_ids=occupied_edge_ids,
    )
    claimed = set(np.asarray(occupied_edge_ids).tolist())
    claimed.update(matching.boundary_edge_ids.tolist())
    tied_edges = matching.boundary_edge_ids.tolist()
    tied_nodes = set(mesh.boundary_edge_nodes[matching.boundary_edge_ids].ravel().tolist())
    interpolated = {}
    for master_edges, slave_edges in nested_pairs:
        checked = prepare_contact_interface(mesh, boundary, master_edges, slave_edges, 0.)
        edge_ids = np.r_[checked.side_a_edge_ids, checked.side_b_edge_ids]
        if claimed.intersection(edge_ids.tolist()):
            raise ValueError("HT_TIE_DUPLICATE_OWNERSHIP")
        master_nodes = checked.side_a_node_ids
        slave_nodes = np.unique(mesh.boundary_edge_nodes[checked.side_b_edge_ids])
        nodes = np.r_[master_nodes, slave_nodes]
        if tied_nodes.intersection(nodes.tolist()):
            raise ValueError("HT_TIE_INTERPOLATED_NODE_JUNCTION")
        master_points_m = mesh.node_loc_xy_m[master_nodes]
        # Select a deterministic nonzero direction along the validated straight support.
        axis = int(np.argmax(np.ptp(master_points_m, axis=0)))
        master_order = np.argsort(master_points_m[:, axis])
        master_nodes = master_nodes[master_order]
        origin_m = mesh.node_loc_xy_m[master_nodes[0]]
        line_m = mesh.node_loc_xy_m[master_nodes[-1]] - origin_m
        length_m = float(np.linalg.norm(line_m))
        tolerance_m = _tie_tolerance_m(master_points_m)
        if not np.isfinite(length_m) or length_m <= tolerance_m:
            raise ValueError("HT_TIE_DEGENERATE_SUPPORT")
        direction = line_m / length_m
        master_coordinate_m = (mesh.node_loc_xy_m[master_nodes] - origin_m) @ direction
        slave_relative_m = mesh.node_loc_xy_m[slave_nodes] - origin_m
        slave_coordinate_m = slave_relative_m @ direction
        off_line_m = slave_relative_m - slave_coordinate_m[:, None]*direction
        if np.any(np.linalg.norm(off_line_m, axis=1) > tolerance_m):
            raise ValueError("HT_TIE_NONCOINCIDENT_SUPPORT")
        if np.any(np.diff(master_coordinate_m) <= tolerance_m):
            raise ValueError("HT_TIE_DEGENERATE_SEGMENT")
        if np.any(np.diff(np.sort(slave_coordinate_m)) <= tolerance_m):
            raise ValueError("HT_TIE_DEGENERATE_SEGMENT")
        # Strong equality requires a common P1 trace; nodal interpolation alone is insufficient.
        distances_m = np.linalg.norm(
            mesh.node_loc_xy_m[master_nodes, None] - mesh.node_loc_xy_m[slave_nodes], axis=2,
        )
        matched = distances_m <= tolerance_m
        if not (np.all(matched.sum(axis=1) == 1) and np.all(matched.sum(axis=0) <= 1)):
            raise ValueError("HT_TIE_NONNESTED_PARTITION")
        for node, coordinate_m, match in zip(
            slave_nodes, slave_coordinate_m, matched.T, strict=True,
        ):
            if match.any():
                interpolated[int(node)] = [(int(master_nodes[np.argmax(match)]), 1.)]
                continue
            right = int(np.searchsorted(master_coordinate_m, coordinate_m))
            if not 0 < right < len(master_nodes):
                raise ValueError("HT_TIE_INTERPOLATION_SUPPORT")
            left = right - 1
            fraction = float((coordinate_m - master_coordinate_m[left]) / (
                master_coordinate_m[right] - master_coordinate_m[left]
            ))
            if not 0. < fraction < 1.:
                raise ValueError("HT_TIE_INTERPOLATION_WEIGHT")
            interpolated[int(node)] = [
                (int(master_nodes[left]), 1. - fraction), (int(master_nodes[right]), fraction),
            ]
        claimed.update(edge_ids.tolist())
        tied_edges.extend(edge_ids.tolist())
        tied_nodes.update(nodes.tolist())
    # Preserve matching equivalence classes; only disjoint slave rows are eliminated additionally.
    _, representatives = np.unique(matching.reduced_node_ids, return_index=True)
    representative = representatives[matching.reduced_node_ids]
    independent = np.array([row for row in representatives if row not in interpolated],
                           dtype=np.int64)
    reduced_column = {int(row): column for column, row in enumerate(independent)}
    rows, columns, weights = [], [], []
    for row in range(mesh.n_node):
        terms = interpolated.get(row, [(int(representative[row]), 1.)])
        for master, weight in terms:
            rows.append(row)
            columns.append(reduced_column[master])
            weights.append(weight)
    prolongation = csr_matrix((weights, (rows, columns)), shape=(mesh.n_node, len(independent)))
    return _InterpolatedContactConstraint(
        _readonly(independent), prolongation, _readonly(np.array(tied_edges, dtype=np.int64)),
    )
