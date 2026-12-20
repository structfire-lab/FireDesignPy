"""Open reentrant radiation using a convex virtual enclosure.

Origin: Wang (2010), Sections 2.1 and 3.1, Eqs. (1)-(9) and (12)-(16).
DOI: 10.1016/j.ijheatmasstransfer.2009.11.013.
Ahn (2015), Section 6.1.2, pp. 192-195, Eqs. (6.1)-(6.3), gives geometric context.
Symbols: F is view factor, J is radiosity, G is irradiation, N is linear edge shape.
The opening is a prescribed diffuse source and a nonreflecting escape boundary.
Wang uses inward-positive flux. This implementation uses outward-positive solid flux.
Partitioning, projection and derivatives are independent weak-form derivations.
No gas participation, convection, occlusion or external shadow multiplier is included.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix

from .._edge_laws import _EdgeLawSet
from ..mesh import ThermalMesh
from .assembly import _indices, _interior_overlap, _readonly
from .radiosity import _real_array, _STEFAN_BOLTZMANN_W_m2K4
from .view_factors import convex_cavity_view_factors


@dataclass(frozen=True, slots=True, eq=False)
class _OpenRadiationGroup:
    """Fixed geometry in local xy metres with one virtual opening.

    vertex_node_ids: int64 (n_edge,), zero-based mesh rows in cyclic order.
    solid_edge_idx: int64 (n_edge-1,), polygon edge rows excluding the opening.
    boundary_edge_ids: int64 (n_edge-1,), actual mesh boundary rows in solid order.
    opening_edge_idx is the zero-based polygon edge row, not a mesh boundary row.
    edge_length_m: float64 (n_edge,), view_factors: float64 (n_edge,n_edge).
    Factor rows emit and columns receive. Emissivity is float64 (n_edge-1,).
    facet_node_ids: int64 (n_edge-1,2), actual independent solid endpoint rows.
    All arrays are copied and read-only. No persistent object IDs are assigned.
    """
    vertex_node_ids: np.ndarray
    solid_edge_idx: np.ndarray
    boundary_edge_ids: np.ndarray
    opening_edge_idx: int
    edge_length_m: np.ndarray
    view_factors: np.ndarray
    emissivity: np.ndarray
    # Actual solid endpoints in polygon order; distinct rows may share a corner coordinate.
    facet_node_ids: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _OpenRadiationResult:
    """Solid outward residual and tangent per unit axial length.

    residual_W_m and external_source_residual_W_m: float64 (n_node,).
    Tangent: CSR float64 (n_node,n_node), residual rows and temperature columns.
    opening_tangent_m: float64 (n_node,n_group), derivative w.r.t. opening W/m2.
    Group flux arrays: float64 (n_edge-1,) in solid polygon order, W/m2.
    Opening powers and closure: tuples of scalar W/m, one per group.
    Opening inward/outgoing gross powers are nonnegative. Net is inward-positive.
    Closure is solid outward power plus net opening inward power.
    """
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    external_source_residual_W_m: np.ndarray
    opening_tangent_m: np.ndarray
    group_outward_flux_W_m2: tuple[np.ndarray, ...]
    opening_inward_power_W_m: tuple[float, ...]
    opening_outgoing_power_W_m: tuple[float, ...]
    opening_net_inward_power_W_m: tuple[float, ...]
    group_balance_W_m: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _OpenRadiationBoundaries:
    """Independent fixed geometry assembly candidate, not a production boundary law."""
    n_node: int
    groups: tuple[_OpenRadiationGroup, ...]

    def evaluate(
        self, nodal_temperature_C: ArrayLike, opening_radiosity_W_m2: ArrayLike,
    ) -> _OpenRadiationResult:
        """Evaluate nodal float64 (n_node,) C and prescribed (n_group,) W/m2.

        Nodal rows refer to the original mesh. Temperature is above absolute zero.
        Opening radiosity is nonnegative and fixed for the nodal tangent.
        No temperature degree of freedom is added to the virtual opening.
        Returned solid residual is outward-positive W/m. Rebuild if geometry changes.
        """
        nodal_temperature_C = _real_array(nodal_temperature_C, "OPEN_NODAL_TEMPERATURE")
        opening_radiosity_W_m2 = _real_array(opening_radiosity_W_m2, "OPEN_RADIOSITY")
        if (nodal_temperature_C.shape != (self.n_node,)
                or np.any(nodal_temperature_C <= -273.15)):
            raise ValueError("HT_CAV_OPEN_TEMPERATURE_DOMAIN")
        if (opening_radiosity_W_m2.shape != (len(self.groups),)
                or np.any(opening_radiosity_W_m2 < 0)):
            raise ValueError("HT_CAV_OPEN_RADIOSITY_DOMAIN")
        residual_W_m = np.zeros(self.n_node)
        external_source_residual_W_m = np.zeros(self.n_node)
        opening_tangent_m = np.zeros((self.n_node, len(self.groups)))
        rows, columns, values = [], [], []
        group_flux, inward, outgoing, net, balance = [], [], [], [], []
        for group_idx, group in enumerate(self.groups):
            nodes, inverse = np.unique(group.facet_node_ids, return_inverse=True)
            solid = group.solid_edge_idx
            opening = group.opening_edge_idx
            length_m = group.edge_length_m[solid]
            emissivity = group.emissivity
            n_local = len(nodes)
            n_solid = len(solid)
            factors = group.view_factors
            opening_source_W_m2 = opening_radiosity_W_m2[group_idx]
            # Origin: Independent linear shape-function quadrature of the blackbody emission.
            coordinate = .5 * (1 + np.array([-np.sqrt(3/5), 0., np.sqrt(3/5)]))
            shape = np.column_stack((1-coordinate, coordinate))
            weight = np.array([5/18, 4/9, 5/18])
            endpoints = inverse.reshape(-1, 2)
            interpolation = np.zeros((n_solid, 3, n_local))
            for edge_idx, pair in enumerate(endpoints):
                interpolation[edge_idx][:, pair] = shape
            temperature_K = interpolation @ (nodal_temperature_C[nodes]+273.15)
            solid_factors = factors[np.ix_(solid, solid)]
            opening_factors = factors[solid, opening]
            # Origin: Wang Eqs. (1)-(9), partitioned with prescribed black opening radiosity.
            reflection_matrix = np.eye(n_solid)-(1-emissivity[:, None])*solid_factors
            try:
                condition_number = np.linalg.cond(reflection_matrix)
                if not np.isfinite(condition_number) or condition_number > 1e10:
                    raise ValueError("HT_CAV_OPEN_CONDITION")
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    emission_W_m2 = _STEFAN_BOLTZMANN_W_m2K4*temperature_K**4
                    emission_tangent_W_m2K = 4*_STEFAN_BOLTZMANN_W_m2K4*temperature_K**3
                    average_emission_W_m2 = emission_W_m2 @ weight
                    average_tangent_W_m2K = np.einsum(
                        "p,ip,ipj->ij", weight, emission_tangent_W_m2K, interpolation,
                    )
                    opening_response = (1-emissivity)*opening_factors
                    right_hand_side = np.column_stack((
                        emissivity*average_emission_W_m2,
                        emissivity[:, None]*average_tangent_W_m2K,
                        opening_response,
                    ))
                    solution = np.linalg.solve(reflection_matrix, right_hand_side)
                    radiosity_W_m2 = solution[:, 0]+solution[:, -1]*opening_source_W_m2
                    irradiation_W_m2 = (solid_factors @ radiosity_W_m2
                                         + opening_factors*opening_source_W_m2)
                    irradiation_tangent_W_m2K = solid_factors @ solution[:, 1:-1]
                    opening_irradiation_response = solid_factors @ solution[:, -1]+opening_factors
                    flux_W_m2 = emissivity*(average_emission_W_m2-irradiation_W_m2)
                    # Origin: Independent weak form and chain rule at fixed irradiation per facet.
                    local_residual_W_m = np.einsum(
                        "i,p,ipj,ip->j", length_m*emissivity, weight, interpolation,
                        emission_W_m2-irradiation_W_m2[:, None],
                    )
                    weighted_interpolation_m = np.einsum(
                        "i,p,ipj->ji", length_m*emissivity, weight, interpolation,
                    )
                    local_tangent_W_mK = np.einsum(
                        "i,p,ipj,ip,ipk->jk", length_m*emissivity, weight,
                        interpolation, emission_tangent_W_m2K, interpolation,
                    )-weighted_interpolation_m @ irradiation_tangent_W_m2K
                    local_opening_tangent_m = -weighted_interpolation_m @ (
                        opening_irradiation_response
                    )
                    inward_W_m = float(group.edge_length_m[opening]*opening_source_W_m2)
                    outgoing_W_m = float(group.edge_length_m[opening]*(
                        factors[opening, solid] @ radiosity_W_m2
                    ))
                    net_W_m = inward_W_m-outgoing_W_m
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValueError("HT_CAV_OPEN_NUMERICS") from exc
            balance_W_m = float(np.sum(local_residual_W_m)+net_W_m)
            scale_W_m = max(float(np.sum(np.abs(length_m*flux_W_m2))),
                            abs(inward_W_m), abs(outgoing_W_m), 1.)
            if abs(balance_W_m) > 1e-8*scale_W_m:
                raise ValueError("HT_CAV_OPEN_ENERGY_CLOSURE")
            np.add.at(residual_W_m, nodes, local_residual_W_m)
            np.add.at(external_source_residual_W_m, nodes,
                      local_opening_tangent_m*opening_source_W_m2)
            opening_tangent_m[nodes, group_idx] += local_opening_tangent_m
            rows.append(np.repeat(nodes, n_local))
            columns.append(np.tile(nodes, n_local))
            values.append(local_tangent_W_mK.ravel())
            group_flux.append(_readonly(flux_W_m2))
            inward.append(inward_W_m)
            outgoing.append(outgoing_W_m)
            net.append(net_W_m)
            balance.append(balance_W_m)
        tangent_W_mK = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(self.n_node, self.n_node),
        ).tocsr()
        tangent_W_mK.eliminate_zeros()
        if not all(np.isfinite(value).all() for value in (
            residual_W_m, tangent_W_mK.data, external_source_residual_W_m, opening_tangent_m,
            inward, outgoing, net, balance,
        )):
            raise ValueError("HT_CAV_OPEN_FINITE")
        return _OpenRadiationResult(
            residual_W_m, tangent_W_mK, external_source_residual_W_m, opening_tangent_m,
            tuple(group_flux), tuple(inward), tuple(outgoing), tuple(net), tuple(balance),
        )


def prepare_open_cavity_boundaries(
    mesh: ThermalMesh, boundary: _EdgeLawSet, cavity_vertex_node_ids: list[ArrayLike],
    opening_edge_idx: list[int], cavity_emissivity: list[ArrayLike], *,
    _solid_facet_node_ids: list[ArrayLike] | None = None,
) -> _OpenRadiationBoundaries:
    """Prepare one convex virtual enclosure per group from actual G1 disabled rows.

    Node arrays (n_edge,) are zero-based cyclic mesh rows in local xy metres.
    Each opening edge index denotes the cyclic edge from row i to row (i+1)%n_edge.
    Emissivity (n_edge-1,) follows remaining edge rows in increasing polygon order.
    The opening must not be a real mesh edge. Actual solid facets must be disabled.
    No user shadow factor is accepted. Nonconvex/occluded groups are rejected.
    Geometry is copied. The caller must rebuild on changes to mesh or boundary laws.
    """
    if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
        raise ValueError("HT_CAV_OPEN_MESH_AND_G1")
    if tuple(edge[1] for edge in boundary._edges) != tuple(
        tuple(pair) for pair in mesh.boundary_edge_nodes
    ):
        raise ValueError("HT_CAV_OPEN_EDGE_BINDING")
    if not len(cavity_vertex_node_ids) or not (
        len(cavity_vertex_node_ids) == len(opening_edge_idx) == len(cavity_emissivity)
    ):
        raise ValueError("HT_CAV_OPEN_GROUP_COUNT")
    edge_lookup = {tuple(sorted(pair)): idx
                   for idx, pair in enumerate(mesh.boundary_edge_nodes.tolist())}
    mesh_edges = {tuple(sorted((triangle[i], triangle[(i+1) % 3])))
                  for triangle in mesh.tri_nodes.tolist() for i in range(3)}
    mesh_edge_loc_xy_m = mesh.node_loc_xy_m[np.array(sorted(mesh_edges), dtype=np.int64)]
    owned_edges, polygons_m, groups = set(), [], []
    facet_groups = ([None] * len(cavity_vertex_node_ids) if _solid_facet_node_ids is None
                    else _solid_facet_node_ids)
    for vertices, opening, emissivity, facets in zip(
        cavity_vertex_node_ids, opening_edge_idx, cavity_emissivity, facet_groups, strict=True,
    ):
        nodes = _indices(vertices, mesh.n_node, "OPEN_VERTEX")
        polygon_m = mesh.node_loc_xy_m[nodes]
        edge_length_m, factors = convex_cavity_view_factors(polygon_m)
        n_edge = len(nodes)
        if type(opening) not in (int, np.int64, np.int32) or not 0 <= opening < n_edge:
            raise ValueError("HT_CAV_OPEN_INDEX")
        solid = np.delete(np.arange(n_edge, dtype=np.int64), opening)
        emissivity = _real_array(emissivity, "OPEN_EMISSIVITY")
        if emissivity.shape != (len(solid),) or np.any((emissivity <= 0) | (emissivity > 1)):
            raise ValueError("HT_CAV_OPEN_EMISSIVITY_DOMAIN")
        pairs = [tuple(sorted(pair)) for pair in zip(nodes.tolist(),
                                                     np.roll(nodes, -1).tolist(), strict=True)]
        if pairs[opening] in mesh_edges:
            raise ValueError("HT_CAV_OPEN_VIRTUAL_EDGE_IS_REAL")
        # A real collinear edge covering part of the opening also blocks the virtual source.
        start_m = polygon_m[opening]
        direction_m = polygon_m[(opening+1) % n_edge]-start_m
        opening_length_m = edge_length_m[opening]
        direction = direction_m/opening_length_m
        relative = (mesh_edge_loc_xy_m-start_m)/opening_length_m
        along = relative @ direction
        normal = relative @ np.array([-direction[1], direction[0]])
        overlap = np.minimum(along.max(axis=1), 1.)-np.maximum(along.min(axis=1), 0.)
        if np.any((np.max(np.abs(normal), axis=1) <= 1e-12) & (overlap > 1e-12)):
            raise ValueError("HT_CAV_OPEN_BLOCKED_VIRTUAL_EDGE")
        solid_nodes = np.column_stack((nodes[solid], nodes[(solid+1) % n_edge]))
        if facets is not None:
            facets = np.asarray(facets)
            if (facets.shape != solid_nodes.shape or facets.dtype.kind not in "iu"
                    or np.any(facets < 0) or np.any(facets >= mesh.n_node)
                    or not np.array_equal(mesh.node_loc_xy_m[facets],
                                          mesh.node_loc_xy_m[solid_nodes])):
                raise ValueError("HT_CAV_OPEN_FACET_COORDINATES")
            solid_nodes = facets
        try:
            edge_ids = np.array([edge_lookup[tuple(sorted(pair))] for pair in solid_nodes],
                                dtype=np.int64)
        except KeyError as exc:
            raise ValueError("HT_CAV_OPEN_UNDECLARED_EDGE") from exc
        if not np.allclose(edge_length_m[solid], mesh.edge_length_m[edge_ids],
                           rtol=1e-10, atol=0):
            raise ValueError("HT_CAV_OPEN_LENGTH_MISMATCH")
        if any(boundary._edges[i][2] != "disabled" for i in edge_ids):
            raise ValueError("HT_CAV_OPEN_EXTERNAL_EDGE_CONFLICT")
        if (len(set(edge_ids.tolist())) != len(edge_ids)
                or owned_edges.intersection(edge_ids.tolist())):
            raise ValueError("HT_CAV_OPEN_DUPLICATE_OWNERSHIP")
        if any(_interior_overlap(polygon_m, other_m) for other_m in polygons_m):
            raise ValueError("HT_CAV_OPEN_GROUP_OVERLAP")
        triangle_m = mesh.node_loc_xy_m[mesh.tri_nodes]
        nearby = np.all(triangle_m.max(axis=1) >= polygon_m.min(axis=0), axis=1)
        nearby &= np.all(triangle_m.min(axis=1) <= polygon_m.max(axis=0), axis=1)
        if any(_interior_overlap(polygon_m, points_m) for points_m in triangle_m[nearby]):
            raise ValueError("HT_CAV_OPEN_SOLID_OVERLAP")
        groups.append(_OpenRadiationGroup(
            _readonly(nodes), _readonly(solid), _readonly(edge_ids), int(opening),
            _readonly(edge_length_m), _readonly(factors), _readonly(emissivity),
            _readonly(solid_nodes),
        ))
        owned_edges.update(edge_ids.tolist())
        polygons_m.append(polygon_m)
    return _OpenRadiationBoundaries(mesh.n_node, tuple(groups))


def prepare_open_facet_boundaries(
    mesh: ThermalMesh, boundary: _EdgeLawSet, facet_node_ids: list[ArrayLike],
    emissivity: list[ArrayLike],
) -> _OpenRadiationBoundaries:
    """Ordered solid facet chain, exact geometric continuity, virtual closing edge.

    Corner coordinates may have separate temperature DOFs.
    Reuse the same convex enclosure geometry and radiosity kernel as R08.
    """
    if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
        raise ValueError("HT_CAV_OPEN_MESH_AND_G1")
    vertices, openings = [], []
    for facets in facet_node_ids:
        facets = np.asarray(facets)
        if (facets.ndim != 2 or facets.shape[1] != 2 or len(facets) < 2
                or facets.dtype.kind not in "iu" or np.any(facets < 0)
                or np.any(facets >= mesh.n_node)):
            raise ValueError("HT_CAV_OPEN_FACET_ROWS")
        if not np.array_equal(mesh.node_loc_xy_m[facets[:-1, 1]],
                              mesh.node_loc_xy_m[facets[1:, 0]]):
            raise ValueError("HT_CAV_OPEN_FACET_CHAIN")
        vertices.append(np.r_[facets[:, 0], facets[-1, 1]])
        openings.append(len(facets))
    return prepare_open_cavity_boundaries(
        mesh, boundary, vertices, openings, emissivity, _solid_facet_node_ids=facet_node_ids,
    )
