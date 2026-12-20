"""View factors for convex two-dimensional closed cavities.

Origin: Independent implementation of the crossed-string relation.
Wang (2010), Section 3.1, Eqs. (12)-(16), is the rectangular verification oracle.
DOI: 10.1016/j.ijheatmasstransfer.2009.11.013.
Symbols: F is the dimensionless view factor and L is the edge length in m.
The local xy polygon is fully visible and extruded per unit axial length.
Nonconvex geometry, occlusion and open cavities are unsupported.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

_GEOMETRY_TOLERANCE = 1e-12
_MATRIX_TOLERANCE = 1e-8


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def convex_cavity_view_factors(vertices_m: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 lengths (n_edge,) in m and factors (n_edge, n_edge).

    Legacy argument vertices_m is the vertex_loc_xy_m array (n_edge, 2), local xy in m.
    Cyclic rows define edges from row i to (i+1) modulo n_edge, with zero-based indexing.
    Factor rows emit and columns receive, in that order.
    The polygon closes implicitly and collinear subdivisions are allowed.
    Repeated vertices, occlusion and nonconvexity are unsupported.
    Each facet is extruded per unit member axial length.
    """
    vertex_loc_xy_m = np.asarray(vertices_m, dtype=np.float64)
    if (vertex_loc_xy_m.ndim != 2 or vertex_loc_xy_m.shape[1] != 2 or len(vertex_loc_xy_m) < 3
            or not np.all(np.isfinite(vertex_loc_xy_m))):
        raise ValueError("HT_CAV_GEOMETRY")
    if len(np.unique(vertex_loc_xy_m, axis=0)) != len(vertex_loc_xy_m):
        raise ValueError("HT_CAV_DUPLICATE_VERTEX")
    extent_m = np.max(np.ptp(vertex_loc_xy_m, axis=0))
    if not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("HT_CAV_GEOMETRY")
    normalized_vertices = (vertex_loc_xy_m - vertex_loc_xy_m[0]) / extent_m
    ends = np.roll(normalized_vertices, -1, axis=0)
    edges = ends - normalized_vertices
    normalized_edge_length = np.linalg.norm(edges, axis=1)
    if np.any(normalized_edge_length <= _GEOMETRY_TOLERANCE):
        raise ValueError("HT_CAV_DEGENERATE_EDGE")
    signed_area = 0.5 * np.sum(_cross(normalized_vertices, ends))
    if abs(signed_area) <= _GEOMETRY_TOLERANCE:
        raise ValueError("HT_CAV_DEGENERATE_AREA")
    # Every edge must support the entire polygon on the interior side.
    sides = np.sign(signed_area) * _cross(
        edges[:, None, :] / normalized_edge_length[:, None, None],
        normalized_vertices[None, :, :] - normalized_vertices[:, None, :],
    )
    if np.any(sides < -_GEOMETRY_TOLERANCE):
        raise ValueError("HT_CAV_NONCONVEX_OR_UNORDERED")
    next_edges = np.roll(edges, -1, axis=0)
    if np.any((np.abs(_cross(edges, next_edges)) <= _GEOMETRY_TOLERANCE**2)
              & (np.sum(edges * next_edges, axis=1) < 0)):
        raise ValueError("HT_CAV_BACKTRACKING")
    # Origin: Independent crossed-string relation for fully visible straight edges.
    # For cyclic orientation the crossed strings connect start/start and end/end.
    normalized_start_distance = np.linalg.norm(
        normalized_vertices[:, None, :] - normalized_vertices[None, :, :], axis=2
    )
    normalized_end_distance = np.linalg.norm(ends[:, None, :] - ends[None, :, :], axis=2)
    normalized_mixed_distance = np.linalg.norm(
        normalized_vertices[:, None, :] - ends[None, :, :], axis=2
    )
    normalized_exchange_length = 0.5 * (
        normalized_start_distance + normalized_end_distance
        - normalized_mixed_distance - normalized_mixed_distance.T
    )
    np.fill_diagonal(normalized_exchange_length, 0.0)
    if np.any(normalized_exchange_length < -_GEOMETRY_TOLERANCE):
        raise ValueError("HT_CAV_NEGATIVE_EXCHANGE")
    normalized_exchange_length = np.maximum(normalized_exchange_length, 0.0)
    view_factors = normalized_exchange_length / normalized_edge_length[:, None]
    # Do not normalize rows: that would hide geometry defects and break reciprocity.
    if (not np.all(np.isfinite(view_factors))
            or np.max(np.abs(view_factors.sum(axis=1) - 1.0)) > _MATRIX_TOLERANCE
            or np.max(view_factors) > 1.0 + _MATRIX_TOLERANCE):
        raise ValueError("HT_CAV_VIEW_FACTOR_CLOSURE")
    edge_length_m = normalized_edge_length * extent_m
    if not np.all(np.isfinite(edge_length_m)) or np.any(edge_length_m <= 0):
        raise ValueError("HT_CAV_EDGE_LENGTH")
    return edge_length_m, view_factors
