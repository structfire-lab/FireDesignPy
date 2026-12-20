"""Closed cavity boundary assembly for linear TRI3 edges.

Origin: Independent weak-form derivation using FireThermalPy mesh.py and solver.py.
Franssen and Gernay (2017), Section 3.1, provides FEM and cavity background.
DOI: 10.1108/JSFE-07-2016-0010.
Symbols: P interpolates nodal temperature and L is the diagonal edge length matrix.
Flux and residual are outward-positive per unit member axial length.
This private candidate is not connected to the production solver.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix

from ..mesh import ThermalMesh
from .radiosity import _real_array, closed_cavity_radiosity
from .view_factors import convex_cavity_view_factors

_GEOMETRY_TOLERANCE = 1e-12


def _indices(values, size, name):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError(f"HT_CAV_{name}_TYPE")
    if np.any(array < 0) or np.any(array >= size):
        raise ValueError(f"HT_CAV_{name}_RANGE")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"HT_CAV_{name}_DUPLICATE")
    return array.astype(np.int64, copy=True)


def _readonly(array):
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


def _interior_overlap(first_m, second_m):
    """Separating-axis test for convex polygons. Boundary contact is permitted."""
    combined_m = np.vstack((first_m, second_m))
    scale_m = np.max(np.ptp(combined_m, axis=0))
    if not np.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("HT_CAV_OVERLAP_SCALE")
    first = (first_m - combined_m[0]) / scale_m
    second = (second_m - combined_m[0]) / scale_m
    edges = np.vstack((np.roll(first, -1, axis=0) - first,
                       np.roll(second, -1, axis=0) - second))
    norms = np.linalg.norm(edges, axis=1)
    if np.any(norms <= _GEOMETRY_TOLERANCE):
        raise ValueError("HT_CAV_OVERLAP_RESOLUTION")
    axes = np.column_stack((-edges[:, 1], edges[:, 0])) / norms[:, None]
    first_projection = first @ axes.T
    second_projection = second @ axes.T
    overlap = (np.minimum(first_projection.max(axis=0), second_projection.max(axis=0))
               - np.maximum(first_projection.min(axis=0), second_projection.min(axis=0)))
    return bool(np.all(overlap > _GEOMETRY_TOLERANCE))


@dataclass(frozen=True, slots=True, eq=False)
class _CavityBoundaryGroup:
    """One convex cavity in cyclic edge order.

    vertex_node_ids and boundary_edge_ids are int64 (n_edge,) zero-based mesh rows.
    They are not persistent IDs and are not renumbered.
    edge_length_m and emissivity are float64 (n_edge,) in m and dimensionless.
    view_factors and interpolation are float64 (n_edge, n_edge).
    Factors emit by row and receive by column.
    Interpolation rows are facets and columns are group-local vertex rows.
    Coordinates are local xy in m and come from the owning mesh.
    """
    vertex_node_ids: np.ndarray
    boundary_edge_ids: np.ndarray
    edge_length_m: np.ndarray
    view_factors: np.ndarray
    emissivity: np.ndarray
    interpolation: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _CavityAssembly:
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    group_balance_W_m: tuple[float, ...]
    group_outward_flux_W_m2: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _ClosedCavityBoundaries:
    n_node: int
    groups: tuple[_CavityBoundaryGroup, ...]

    def evaluate(self, temperature_C: ArrayLike) -> _CavityAssembly:
        """Assemble outward-positive residual and consistent global sparse tangent.

        temperature_C is float64 (n_node,) in C, indexed by zero-based mesh rows.
        Residual is float64 (n_node,) W/m and tangent is CSR (n_node, n_node) W/(m K).
        Tangent rows are residuals and columns are nodal temperature derivatives.
        Each group returns a scalar balance W/m and (n_edge,) outward flux W/m2.
        """
        temperature_C = _real_array(temperature_C, "NODAL_TEMPERATURE")
        if temperature_C.shape != (self.n_node,) or np.any(temperature_C <= -273.15):
            raise ValueError("HT_CAV_NODAL_TEMPERATURE_DOMAIN")
        residual_W_m = np.zeros(self.n_node, dtype=np.float64)
        rows, columns, values, group_balance_W_m, group_outward_flux_W_m2 = [], [], [], [], []
        for group in self.groups:
            nodes = group.vertex_node_ids
            interpolation = group.interpolation
            facet_temperature_C = interpolation @ temperature_C[nodes]
            radiation = closed_cavity_radiosity(
                group.edge_length_m, group.view_factors, facet_temperature_C, group.emissivity
            )
            # Origin: Independent linear-edge projection P.T L and chain rule.
            weighted_interpolation_m = interpolation.T * group.edge_length_m
            local_residual_W_m = weighted_interpolation_m @ radiation.outward_flux_W_m2
            local_tangent_W_mK = weighted_interpolation_m @ radiation.tangent_W_m2K @ interpolation
            np.add.at(residual_W_m, nodes, local_residual_W_m)
            rows.append(np.repeat(nodes, len(nodes)))
            columns.append(np.tile(nodes, len(nodes)))
            values.append(local_tangent_W_mK.ravel())
            group_balance_W_m.append(radiation.balance_W_m)
            group_outward_flux_W_m2.append(_readonly(radiation.outward_flux_W_m2))
        tangent_W_mK = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(self.n_node, self.n_node),
        ).tocsr()
        tangent_W_mK.eliminate_zeros()
        if not (np.isfinite(residual_W_m).all() and np.isfinite(tangent_W_mK.data).all()):
            raise ValueError("HT_CAV_ASSEMBLY_FINITE")
        return _CavityAssembly(
            residual_W_m, tangent_W_mK, tuple(group_balance_W_m), tuple(group_outward_flux_W_m2)
        )


def prepare_closed_cavity_boundaries(
    mesh: ThermalMesh, cavity_vertex_node_ids: list[ArrayLike],
    cavity_emissivity: list[ArrayLike], *, disabled_edge_ids: ArrayLike,
) -> _ClosedCavityBoundaries:
    """Prepare explicit closed groups with caller-declared disabled external laws.

    This independent candidate cannot certify the caller's actual external boundary laws.
    Each group uses zero-based node rows (n_edge,) and float64 emissivity (n_edge,).
    disabled_edge_ids contains zero-based declared boundary rows, not persistent IDs.
    Geometry and emissivity are copied.
    Rebuild the candidate if the mesh changes.
    """
    if not isinstance(mesh, ThermalMesh):
        raise ValueError("HT_CAV_MESH_TYPE")
    if len(cavity_vertex_node_ids) != len(cavity_emissivity) or not len(cavity_emissivity):
        raise ValueError("HT_CAV_GROUP_COUNT")
    disabled = set(_indices(disabled_edge_ids, mesh.n_edge, "DISABLED_EDGE").tolist())
    edge_lookup = {tuple(sorted(pair)): index
                   for index, pair in enumerate(mesh.boundary_edge_nodes.tolist())}
    owned_edges = set()
    polygons_m, groups = [], []
    for vertex_ids, emissivity in zip(cavity_vertex_node_ids, cavity_emissivity, strict=True):
        nodes = _indices(vertex_ids, mesh.n_node, "VERTEX")
        vertex_loc_xy_m = mesh.node_loc_xy_m[nodes]
        edge_length_m, view_factors = convex_cavity_view_factors(vertex_loc_xy_m)
        emissivity = _real_array(emissivity, "EMISSIVITY")
        if emissivity.shape != (len(nodes),) or np.any((emissivity <= 0) | (emissivity > 1)):
            raise ValueError("HT_CAV_EMISSIVITY_DOMAIN")
        try:
            edge_ids = np.array([edge_lookup[tuple(sorted((start, end)))]
                                 for start, end in zip(nodes.tolist(),
                                                       np.roll(nodes, -1).tolist(), strict=True)])
        except KeyError as exc:
            raise ValueError("HT_CAV_UNDECLARED_EDGE") from exc
        edge_set = set(edge_ids.tolist())
        if edge_set & owned_edges:
            raise ValueError("HT_CAV_DUPLICATE_OWNERSHIP")
        if not edge_set <= disabled:
            raise ValueError("HT_CAV_EXTERNAL_EDGE_CONFLICT")
        if any(_interior_overlap(vertex_loc_xy_m, other_m) for other_m in polygons_m):
            raise ValueError("HT_CAV_GROUP_OVERLAP")
        # Reject solid material inside the proposed cavity, including isolated obstacles.
        triangle_vertex_loc_xy_m = mesh.node_loc_xy_m[mesh.tri_nodes]
        nearby = np.all(
            triangle_vertex_loc_xy_m.max(axis=1) >= vertex_loc_xy_m.min(axis=0), axis=1
        )
        nearby &= np.all(
            triangle_vertex_loc_xy_m.min(axis=1) <= vertex_loc_xy_m.max(axis=0), axis=1
        )
        if any(_interior_overlap(vertex_loc_xy_m, triangle_m)
               for triangle_m in triangle_vertex_loc_xy_m[nearby]):
            raise ValueError("HT_CAV_SOLID_OVERLAP")
        interpolation = 0.5 * (np.eye(len(nodes)) + np.roll(np.eye(len(nodes)), 1, axis=1))
        groups.append(_CavityBoundaryGroup(*map(_readonly, (
            nodes, edge_ids, edge_length_m, view_factors, emissivity, interpolation,
        ))))
        owned_edges.update(edge_set)
        polygons_m.append(vertex_loc_xy_m)
    return _ClosedCavityBoundaries(mesh.n_node, tuple(groups))
