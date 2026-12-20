"""Fixed closed-cavity and contact ownership for declared TRI3 boundary rows.

Origin: Independent geometric partition and weak-form superposition.
The geometry and physics kernels are reused from cavity/visibility.py and
contact/interface.py. No third-party solver code is used.
No global solid mesh certification, perfect tying, open cavities or cache admission.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .._edge_laws import _EdgeLawSet
from ..contact.interface import _ContactInterface, prepare_contact_interface
from ..mesh import ThermalMesh
from .assembly import (
    _CavityBoundaryGroup,
    _ClosedCavityBoundaries,
    _indices,
    _interior_overlap,
    _readonly,
)
from .consistent_assembly import _ConsistentCavityBoundaries
from .coupled_assembly import _CoupledCavityBoundaries
from .radiosity import _real_array
from .visibility import _cross, _polygon_geometry, visible_cavity_view_factors

_TOLERANCE = 1e-12


def _partition_polygon(vertex_loc_xy_m: np.ndarray) -> np.ndarray:
    """Triangulate a validated simple ring with collinear vertices permitted."""
    geometry = _polygon_geometry(vertex_loc_xy_m)
    normalized_vertices, _, _, _, _, orientation, extent_m = geometry
    remaining = list(range(len(normalized_vertices)))
    triangles = []
    # Origin: Independent ear clipping of a simple polygon for overlap tests only.
    while len(remaining) > 3:
        for index, current in enumerate(remaining):
            previous = remaining[index-1]
            following = remaining[(index+1) % len(remaining)]
            triangle = normalized_vertices[[previous, current, following]]
            turn = orientation*_cross(triangle[1]-triangle[0], triangle[2]-triangle[1])
            if abs(turn) <= _TOLERANCE:
                if np.dot(triangle[1]-triangle[0], triangle[2]-triangle[1]) > 0:
                    remaining.pop(index)
                    break
                continue
            if turn < 0:
                continue
            others = [row for row in remaining if row not in (previous, current, following)]
            offsets = normalized_vertices[others, None, :]-triangle[None, :, :]
            sides = np.roll(triangle, -1, axis=0)-triangle
            if np.any(np.all(orientation*_cross(sides, offsets) >= -_TOLERANCE, axis=1)):
                continue
            triangles.append(triangle)
            remaining.pop(index)
            break
        else:
            raise ValueError("HT_CAV_PARTITION_NO_VALID_EAR")
    triangles.append(normalized_vertices[remaining])
    partition = np.array(triangles)
    areas = orientation*_cross(partition[:, 1]-partition[:, 0],
                               partition[:, 2]-partition[:, 0])
    area = orientation*np.sum(_cross(normalized_vertices,
                                    np.roll(normalized_vertices, -1, axis=0)))
    if np.any(areas <= _TOLERANCE) or abs(areas.sum()-area) > 1e-10*area:
        raise ValueError("HT_CAV_PARTITION_AREA")
    return partition*extent_m+vertex_loc_xy_m[0]


def _overlap_partition(first_m: np.ndarray, second_m: np.ndarray) -> bool:
    """Check positive area overlap of two triangle sets, allowing boundary contact."""
    lower_m = second_m.min(axis=1)
    upper_m = second_m.max(axis=1)
    for triangle_m in first_m:
        nearby = np.all(upper_m >= triangle_m.min(axis=0), axis=1)
        nearby &= np.all(lower_m <= triangle_m.max(axis=0), axis=1)
        if any(_interior_overlap(triangle_m, other_m) for other_m in second_m[nearby]):
            return True
    return False


@dataclass(frozen=True, slots=True, eq=False)
class _InternalBoundaryAssembly:
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    cavity_balance_W_m: tuple[float, ...]
    contact_balance_W_m: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _InternalBoundaries:
    n_node: int
    cavity: _ConsistentCavityBoundaries | None
    contacts: tuple[_ContactInterface, ...]
    edge_owners: tuple[str | None, ...]

    def evaluate(self, temperature_C: ArrayLike) -> _InternalBoundaryAssembly:
        """Float64 (n_node,) Celsius by mesh row, outward W/m, CSR W/(m K).

        Each balance is W/m per group or interface. Geometry is fixed at preparation.
        """
        temperature_C = _real_array(temperature_C, "INTERNAL_TEMPERATURE")
        if temperature_C.shape != (self.n_node,) or np.any(temperature_C <= -273.15):
            raise ValueError("HT_INTERNAL_TEMPERATURE_DOMAIN")
        residual_W_m = np.zeros(self.n_node)
        tangent_W_mK = csr_matrix((self.n_node, self.n_node))
        cavity_balance_W_m = ()
        if self.cavity is not None:
            result = self.cavity.evaluate(temperature_C)
            residual_W_m += result.residual_W_m
            tangent_W_mK += result.tangent_W_mK
            cavity_balance_W_m = tuple(
                radiation+convection for radiation, convection in zip(
                    result.group_radiation_balance_W_m,
                    result.group_convection_balance_W_m, strict=True))
        contact_balance_W_m = []
        for contact in self.contacts:
            result = contact.evaluate(temperature_C)
            residual_W_m += result.residual_W_m
            tangent_W_mK += result.tangent_W_mK
            contact_balance_W_m.append(result.balance_W_m)
        return _InternalBoundaryAssembly(residual_W_m, tangent_W_mK,
                                         cavity_balance_W_m, tuple(contact_balance_W_m))


def prepare_internal_boundaries(
    mesh: ThermalMesh, boundary: _EdgeLawSet,
    cavity_vertex_node_ids: list[ArrayLike], cavity_emissivity: list[ArrayLike],
    cavity_h_conv_W_m2K: list[ArrayLike],
    contact_specs: list[tuple[ArrayLike, ArrayLike, float]],
) -> _InternalBoundaries:
    """Prepare single-ring cavities and finite straight contacts using actual G1 rows.

    Node and declared edge indices are zero-based integers, not persistent IDs.
    Coordinates are float64 local xy m. Each cavity has (n_edge,) cyclic node rows,
    emissivities in (0,1] and fixed nonnegative h in W/(m2 K).
    Each contact specifies two integer edge row vectors and conductance W/(m2 K).
    All owned edges must be disabled in G1. Unowned edges keep their original law.
    Rebuild if geometry or coefficients change. No automatic lifetime protection.
    """
    if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
        raise ValueError("HT_INTERNAL_MESH_AND_G1_REQUIRED")
    if tuple(edge[1] for edge in boundary._edges) != tuple(map(tuple, mesh.boundary_edge_nodes)):
        raise ValueError("HT_INTERNAL_G1_EDGE_BINDING")
    if not len(cavity_vertex_node_ids) == len(cavity_emissivity) == len(cavity_h_conv_W_m2K):
        raise ValueError("HT_INTERNAL_CAVITY_GROUP_COUNT")
    lookup = {tuple(sorted(pair)): index
              for index, pair in enumerate(mesh.boundary_edge_nodes.tolist())}
    owners: list[str | None] = [None]*mesh.n_edge
    solid_triangles_m = mesh.node_loc_xy_m[mesh.tri_nodes]
    groups, coefficients, partitions, contacts = [], [], [], []

    def claim(edge_ids, owner):
        for edge_idx in edge_ids:
            if owners[edge_idx] is not None:
                raise ValueError("HT_INTERNAL_DUPLICATE_OWNERSHIP")
            if boundary._edges[edge_idx][2] != "disabled":
                raise ValueError("HT_INTERNAL_EXTERNAL_EDGE_CONFLICT")
            owners[edge_idx] = owner

    for group_idx, (nodes, emissivity, h_conv_W_m2K) in enumerate(zip(
        cavity_vertex_node_ids, cavity_emissivity, cavity_h_conv_W_m2K, strict=True,
    )):
        nodes = _indices(nodes, mesh.n_node, "INTERNAL_CAVITY_NODE")
        vertex_loc_xy_m = mesh.node_loc_xy_m[nodes]
        partition_m = _partition_polygon(vertex_loc_xy_m)
        try:
            edge_ids = np.array([lookup[tuple(sorted(pair))] for pair in
                                 zip(nodes.tolist(), np.roll(nodes, -1).tolist(), strict=True)])
        except KeyError as exc:
            raise ValueError("HT_INTERNAL_UNDECLARED_CAVITY_EDGE") from exc
        claim(edge_ids, f"cavity:{group_idx}")
        if _overlap_partition(partition_m, solid_triangles_m):
            raise ValueError("HT_INTERNAL_CAVITY_SOLID_OVERLAP")
        if any(_overlap_partition(partition_m, other_m) for other_m in partitions):
            raise ValueError("HT_INTERNAL_CAVITY_GROUP_OVERLAP")
        edge_length_m, view_factors = visible_cavity_view_factors(vertex_loc_xy_m)
        emissivity = _real_array(emissivity, "INTERNAL_EMISSIVITY")
        h_conv_W_m2K = _real_array(h_conv_W_m2K, "INTERNAL_CONVECTION")
        if (emissivity.shape != edge_length_m.shape or np.any(emissivity <= 0)
                or np.any(emissivity > 1)):
            raise ValueError("HT_INTERNAL_EMISSIVITY_DOMAIN")
        if h_conv_W_m2K.shape != edge_length_m.shape or np.any(h_conv_W_m2K < 0):
            raise ValueError("HT_INTERNAL_CONVECTION_DOMAIN")
        n_edge = len(nodes)
        interpolation = .5*(np.eye(n_edge)+np.roll(np.eye(n_edge), 1, axis=1))
        groups.append(_CavityBoundaryGroup(*map(_readonly, (
            nodes, edge_ids, edge_length_m, view_factors, emissivity, interpolation,
        ))))
        coefficients.append(_readonly(h_conv_W_m2K))
        partitions.append(partition_m)
    for contact_idx, (side_a, side_b, conductance_W_m2K) in enumerate(contact_specs):
        contact = prepare_contact_interface(mesh, boundary, side_a, side_b, conductance_W_m2K)
        claim(np.r_[contact.side_a_edge_ids, contact.side_b_edge_ids], f"contact:{contact_idx}")
        contacts.append(contact)
    cavity = None
    if groups:
        cavity = _ConsistentCavityBoundaries(_CoupledCavityBoundaries(
            _ClosedCavityBoundaries(mesh.n_node, tuple(groups)), tuple(coefficients),
            "gauss_emission",
        ))
    return _InternalBoundaries(mesh.n_node, cavity, tuple(contacts), tuple(owners))
