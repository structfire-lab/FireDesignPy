"""Finite thermal contact conductance on matching straight interface supports.

Origin: Independent linear weak form of equal and opposite interface heat flux.
Franssen and Gernay (2017), Section 3.3, DOI 10.1108/JSFE-07-2016-0010,
provides contact modelling background, not this zero-thickness interface discretization.
Symbols: N is the linear edge shape function and h is fixed contact conductance.
No gap radiation, perfect tying, pressure dependence or production solver linkage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix

from .._edge_laws import _EdgeLawSet
from ..cavity.assembly import _indices, _readonly
from ..cavity.radiosity import _real_array
from ..mesh import ThermalMesh

_TOLERANCE = 1e-10


@dataclass(frozen=True, slots=True, eq=False)
class _ContactAssembly:
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    side_a_outward_power_W_m: float
    balance_W_m: float


@dataclass(frozen=True, slots=True, eq=False)
class _ContactInterface:
    """Captured contact topology and sparse matrix in zero-based mesh row order.

    Each side edge/node vector is int64. The matrix is float64 CSR W/(m K).
    """

    n_node: int
    side_a_node_ids: np.ndarray
    side_a_edge_ids: np.ndarray
    side_b_edge_ids: np.ndarray
    tangent_W_mK: csr_matrix

    def evaluate(self, temperature_C: ArrayLike) -> _ContactAssembly:
        """Float64 (n_node,) Celsius in zero-based mesh rows, above absolute zero.

        Returns outward residual W/m and CSR tangent W/(m K), per axial length.
        Positive side_a_outward_power_W_m denotes heat transfer from A to B.
        """
        temperature_C = _real_array(temperature_C, "CONTACT_TEMPERATURE")
        if temperature_C.shape != (self.n_node,) or np.any(temperature_C <= -273.15):
            raise ValueError("HT_CONTACT_TEMPERATURE_DOMAIN")
        delta_temperature_K = temperature_C-temperature_C[0]
        residual_W_m = self.tangent_W_mK @ delta_temperature_K
        if not np.isfinite(residual_W_m).all():
            raise ValueError("HT_CONTACT_RESIDUAL_FINITE")
        return _ContactAssembly(residual_W_m, self.tangent_W_mK.copy(),
                                float(residual_W_m[self.side_a_node_ids].sum()),
                                float(residual_W_m.sum()))


def prepare_contact_interface(
    mesh: ThermalMesh, boundary: _EdgeLawSet, side_a_edge_ids: ArrayLike,
    side_b_edge_ids: ArrayLike, contact_conductance_W_m2K: float,
) -> _ContactInterface:
    """Prepare one coincident straight interface, with independent node sets.

    Side arrays are (n_edge,) integer zero-based declared mesh edge rows.
    Local xy coordinates are m. Each side must cover the same full line interval.
    The sides may have different segment partitions. Solids must occupy opposite sides.
    Boundary must be actual ordered G1 with disabled contact edges.
    Conductance is a finite nonnegative scalar W/(m2 K), fixed in time and temperature.
    Geometry and coefficients are captured at preparation. Rebuild after mesh changes.
    No automatic inter-interface ownership or production cache certification.
    """
    if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
        raise ValueError("HT_CONTACT_MESH_AND_G1_REQUIRED")
    if tuple(edge[1] for edge in boundary._edges) != tuple(map(tuple, mesh.boundary_edge_nodes)):
        raise ValueError("HT_CONTACT_G1_EDGE_BINDING")
    conductance_W_m2K = _real_array(contact_conductance_W_m2K, "CONTACT_CONDUCTANCE")
    if conductance_W_m2K.ndim != 0 or conductance_W_m2K < 0:
        raise ValueError("HT_CONTACT_CONDUCTANCE_DOMAIN")
    side_a = _indices(side_a_edge_ids, mesh.n_edge, "CONTACT_A_EDGE")
    side_b = _indices(side_b_edge_ids, mesh.n_edge, "CONTACT_B_EDGE")
    if not len(side_a) or not len(side_b) or np.intersect1d(side_a, side_b).size:
        raise ValueError("HT_CONTACT_SIDE_OWNERSHIP")
    if any(boundary._edges[index][2] != "disabled" for index in np.r_[side_a, side_b]):
        raise ValueError("HT_CONTACT_EXTERNAL_EDGE_CONFLICT")
    side_a_nodes = np.unique(mesh.boundary_edge_nodes[side_a])
    side_b_nodes = np.unique(mesh.boundary_edge_nodes[side_b])
    if np.intersect1d(side_a_nodes, side_b_nodes).size:
        raise ValueError("HT_CONTACT_SHARED_NODE")
    all_points_m = mesh.node_loc_xy_m[np.r_[side_a_nodes, side_b_nodes]]
    extent_m = float(np.max(np.ptp(all_points_m, axis=0)))
    first_points_m = mesh.node_loc_xy_m[mesh.boundary_edge_nodes[side_a[0]]]
    origin_m = first_points_m[0]
    direction = first_points_m[1]-origin_m
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    tolerance_m = _TOLERANCE*extent_m
    if np.max(np.abs((all_points_m-origin_m) @ normal)) > tolerance_m:
        raise ValueError("HT_CONTACT_NONCOINCIDENT_LINE")

    def intervals(edge_ids):
        pieces = []
        signs = []
        for edge_id in edge_ids:
            nodes = mesh.boundary_edge_nodes[edge_id]
            coordinates_m = (mesh.node_loc_xy_m[nodes]-origin_m) @ direction
            order = np.argsort(coordinates_m)
            left_m, right_m = coordinates_m[order]
            if right_m-left_m <= tolerance_m:
                raise ValueError("HT_CONTACT_EDGE_RESOLUTION")
            belongs = np.sum(np.isin(mesh.tri_nodes, nodes), axis=1) == 2
            if np.count_nonzero(belongs) != 1:
                raise ValueError("HT_CONTACT_EDGE_OWNER")
            owner_nodes = mesh.tri_nodes[belongs][0]
            opposite = owner_nodes[~np.isin(owner_nodes, nodes)][0]
            signed_distance_m = (mesh.node_loc_xy_m[opposite]-origin_m) @ normal
            if abs(signed_distance_m) <= tolerance_m:
                raise ValueError("HT_CONTACT_OWNER_SIDE_RESOLUTION")
            signs.append(np.sign(signed_distance_m))
            pieces.append((float(left_m), float(right_m), nodes[order]))
        pieces.sort(key=lambda piece: piece[0])
        if len(set(signs)) != 1:
            raise ValueError("HT_CONTACT_INCONSISTENT_OWNER_SIDE")
        for first, second in zip(pieces[:-1], pieces[1:], strict=True):
            if abs(first[1]-second[0]) > tolerance_m or first[2][1] != second[2][0]:
                raise ValueError("HT_CONTACT_SIDE_GAP_OVERLAP_OR_DISCONNECTED_NODE")
        return pieces, signs[0]

    first, first_sign = intervals(side_a)
    second, second_sign = intervals(side_b)
    if first_sign == second_sign:
        raise ValueError("HT_CONTACT_SAME_SOLID_SIDE")
    if (abs(first[0][0]-second[0][0]) > tolerance_m
            or abs(first[-1][1]-second[-1][1]) > tolerance_m):
        raise ValueError("HT_CONTACT_SUPPORT_MISMATCH")
    rows, columns, values = [], [], []
    # Origin: Integral of h*(N_a,-N_b)^T*(N_a,-N_b) over overlap intervals.
    for left_a_m, right_a_m, nodes_a in first:
        for left_b_m, right_b_m, nodes_b in second:
            start_m = max(left_a_m, left_b_m)
            end_m = min(right_a_m, right_b_m)
            if end_m <= start_m:
                continue
            points_m = start_m+(end_m-start_m)*np.array([.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)])
            coordinate_a = (points_m-left_a_m)/(right_a_m-left_a_m)
            coordinate_b = (points_m-left_b_m)/(right_b_m-left_b_m)
            shape = np.column_stack((1-coordinate_a, coordinate_a,
                                     coordinate_b-1, -coordinate_b))
            local_tangent_W_mK = float(conductance_W_m2K)*(end_m-start_m)/2*(shape.T @ shape)
            nodes = np.r_[nodes_a, nodes_b]
            rows.extend(np.repeat(nodes, 4))
            columns.extend(np.tile(nodes, 4))
            values.extend(local_tangent_W_mK.ravel())
    tangent_W_mK = coo_matrix((values, (rows, columns)),
                              shape=(mesh.n_node, mesh.n_node)).tocsr()
    tangent_W_mK.eliminate_zeros()
    if not np.isfinite(tangent_W_mK.data).all():
        raise ValueError("HT_CONTACT_TANGENT_FINITE")
    for array in (tangent_W_mK.data, tangent_W_mK.indices, tangent_W_mK.indptr):
        array.setflags(write=False)
    return _ContactInterface(mesh.n_node, _readonly(side_a_nodes), _readonly(side_a),
                             _readonly(side_b), tangent_W_mK)
