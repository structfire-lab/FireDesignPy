"""Independent facet-node mapping for fixed closed and open diffuse-gray cavities.

Origin: Independent extension of R05 linear-edge weak form.
Wang (2010), Eqs. (1)-(9), DOI 10.1016/j.ijheatmasstransfer.2009.11.013.
The geometric ring closes by coordinate, not by temperature degree of freedom.
Symbols: N is linear edge shape, L is length, and T is temperature.
Open groups reuse the R08 prescribed diffuse opening kernel.
No production linkage, island or lifetime/cache admission.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix

from .._edge_laws import _EdgeLawSet
from ..cavity.assembly import _readonly
from ..cavity.boundary_ownership import _overlap_partition, _partition_polygon
from ..cavity.consistent_assembly import _edge_projection_correction
from ..cavity.convection import equilibrium_cavity_convection
from ..cavity.open_radiation import (
    _OpenRadiationBoundaries,
    _OpenRadiationGroup,
    prepare_open_facet_boundaries,
)
from ..cavity.radiosity import (
    _MATRIX_TOLERANCE,
    _real_array,
    _STEFAN_BOLTZMANN_W_m2K4,
    closed_cavity_radiosity,
)
from ..cavity.visibility import _MAX_EDGE, visible_cavity_view_factors
from ..contact.constraint import _ContactConstraint, prepare_matching_contact_constraint
from ..contact.interface import _ContactInterface, prepare_contact_interface
from ..mesh import ThermalMesh
from .lifetime import _data_seal


@dataclass(frozen=True, slots=True, eq=False)
class _ClosedGeometryRequest:
    mesh_sha256: str
    receiver_sha256: str
    provider_id: str
    facet_node_ids: tuple[tuple[int, int], ...]
    boundary_edge_ids: tuple[int, ...]
    vertices_m: tuple[tuple[float, float], ...]
    emissivity: tuple[float, ...]
    h_conv_W_m2K: tuple[float, ...]
    law_profile: str = "r09-closed-gray-fixed"
    sigma_W_m2K4: float = _STEFAN_BOLTZMANN_W_m2K4
    offset_K: float = 273.15
    ring_sizes: tuple[int, ...] = ()
    aperture_edge_index: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _ClosedGeometryResponse:
    request: _ClosedGeometryRequest
    boundary_edge_ids: tuple[int, ...]
    lengths_m: np.ndarray
    factors: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _ClosedGeometryProvider:
    receiver_sha256: str
    provider_id: str
    evaluate: Callable[[_ClosedGeometryRequest], _ClosedGeometryResponse]


def _closed_mesh_digest(mesh):
    # Reuse FireExchange's exact array encoding without altering its schema or cache identity.
    from fireexchange import array_digest
    from fireexchange.canonical import canonical_sha256

    return canonical_sha256(
        "research.r09-provider-mesh/0.1",
        [
            array_digest(np.asarray(mesh.node_loc_xy_m, dtype="<f8")),
            array_digest(np.asarray(mesh.tri_nodes, dtype="<i8")),
            array_digest(np.asarray(mesh.tri_material_id, dtype="<i8")),
            array_digest(np.asarray(mesh.boundary_edge_nodes, dtype="<i8")),
        ],
    )


def _capture_provider_array(raw, shape):
    array = np.asarray(raw)
    if array.shape != shape:
        raise ValueError("HT_FACET_PROVIDER_SHAPE")
    if array.dtype.kind != "f" or array.dtype.itemsize != 8:
        raise ValueError("HT_FACET_PROVIDER_BINARY64")
    # Validate and consume the same copy. Immutable bytes also prevent setflags(write=True).
    snapshot = _immutable_snapshot(np.asarray(array, dtype=np.float64))
    if not np.isfinite(snapshot).all():
        raise ValueError("HT_FACET_PROVIDER_NONFINITE")
    return snapshot


def _immutable_snapshot(array):
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _provider_factors(provider, request):
    response = provider.evaluate(request)
    if type(response) is not _ClosedGeometryResponse or response.request is not request:
        raise ValueError("HT_FACET_PROVIDER_STALE_REQUEST")
    if (
        type(response.boundary_edge_ids) is not tuple
        or any(type(edge) is not int for edge in response.boundary_edge_ids)
        or response.boundary_edge_ids != request.boundary_edge_ids
    ):
        raise ValueError("HT_FACET_PROVIDER_ORDER")
    count = len(request.boundary_edge_ids)
    lengths_m = _capture_provider_array(response.lengths_m, (count,))
    factors = _capture_provider_array(response.factors, (count, count))
    if np.any(lengths_m <= 0):
        raise ValueError("HT_FACET_PROVIDER_LENGTH")
    exchange = (lengths_m / lengths_m.max())[:, None] * factors
    if (
        np.any(factors < 0)
        or np.any(factors > 1)
        or np.any(np.diag(factors) != 0)
        or np.max(np.abs(factors.sum(axis=1) - 1)) > 1e-9
        or np.max(np.abs(exchange - exchange.T)) > _MATRIX_TOLERANCE
    ):
        raise ValueError("HT_FACET_PROVIDER_RAW_FACTORS")
    return lengths_m, factors


@dataclass(frozen=True, slots=True, eq=False)
class _FacetGroup:
    """Int64 (n_edge,2) endpoint rows in geometric cyclic order, local xy m.

    Edge rows are zero-based declared boundary rows. Lengths in m and fixed h in W/m2K.
    Emissivity and view factors are dimensionless. F rows emit and columns receive.
    """
    facet_node_ids: np.ndarray
    boundary_edge_ids: np.ndarray
    edge_length_m: np.ndarray
    view_factors: np.ndarray
    emissivity: np.ndarray
    h_conv_W_m2K: np.ndarray
    provider_request: _ClosedGeometryRequest | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _CavityOpeningInput:
    facets: tuple[np.ndarray, ...]
    emissivity: tuple[np.ndarray, ...]
    source_W_m2: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _MatchingContactInput:
    finite: tuple[tuple[np.ndarray, np.ndarray, float], ...]
    perfect: tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclass(frozen=True, slots=True, eq=False)
class _FacetPreparationInput:
    """Explicit Phase A input. The transient review owns the solid-material configuration."""

    mesh: ThermalMesh
    boundary: _EdgeLawSet
    closed_groups: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    island: np.ndarray | None
    island_aperture_index: int | None
    opening: _CavityOpeningInput | None
    contact: _MatchingContactInput | None
    providers: tuple[_ClosedGeometryProvider, ...]
    mesh_sha256: str
    mesh_seal: tuple
    boundary_seal: tuple


def _freeze_node_rows(values, reason):
    rows = np.asarray(values)
    if rows.dtype.kind not in "iu":
        raise ValueError(reason)
    return _immutable_snapshot(rows)


def _freeze_contact_side(side_a, side_b):
    return (
        _freeze_node_rows(side_a, "HT_CAV_CONTACT_A_EDGE_TYPE"),
        _freeze_node_rows(side_b, "HT_CAV_CONTACT_B_EDGE_TYPE"),
    )


def _freeze_contact_input(finite, perfect):
    specs = []
    for side_a, side_b, conductance in finite:
        value = _real_array(conductance, "CONTACT_CONDUCTANCE")
        if value.ndim != 0 or value < 0:
            raise ValueError("HT_CONTACT_CONDUCTANCE_DOMAIN")
        specs.append((*_freeze_contact_side(side_a, side_b), float(value)))
    return _MatchingContactInput(
        tuple(specs), tuple(_freeze_contact_side(a, b) for a, b in perfect),
    )


@dataclass(frozen=True, slots=True, eq=False)
class _AdmittedClosedGroup:
    provider: _ClosedGeometryProvider
    request: _ClosedGeometryRequest
    endpoints: np.ndarray
    edge_ids: np.ndarray
    expected_lengths_m: np.ndarray
    emissivity: np.ndarray
    h_conv_W_m2K: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _FacetAssembly:
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    radiation_balance_W_m: tuple[float, ...]
    convection_balance_W_m: tuple[float, ...]
    contact_balance_W_m: tuple[float, ...]
    opening_inward_power_W_m: tuple[float, ...]
    opening_outgoing_power_W_m: tuple[float, ...]
    opening_net_inward_power_W_m: tuple[float, ...]
    opening_balance_W_m: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _AdmittedContact:
    matching_constraint: _ContactConstraint
    matching_pairs: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    conductances_W_m2K: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _FacetBoundaries:
    n_node: int
    groups: tuple[_FacetGroup, ...]
    contacts: tuple[_ContactInterface, ...]
    edge_owners: tuple[str | None, ...]
    open_radiation: _OpenRadiationBoundaries | None
    opening_radiosity_W_m2: np.ndarray
    admitted_contact: _AdmittedContact | None = None
    open_island_request: _ClosedGeometryRequest | None = None

    def evaluate(self, temperature_C: ArrayLike) -> _FacetAssembly:
        """Float64 (n_node,) Celsius by mesh row, outward W/m, CSR W/(m K)."""
        temperature_C = _real_array(temperature_C, "FACET_TEMPERATURE")
        if temperature_C.shape != (self.n_node,) or np.any(temperature_C <= -273.15):
            raise ValueError("HT_FACET_TEMPERATURE_DOMAIN")
        residual_W_m = np.zeros(self.n_node)
        tangent_W_mK = csr_matrix((self.n_node, self.n_node))
        radiation_balances, convection_balances, contact_balances = [], [], []
        coordinate = np.array([.5-np.sqrt(3/5)/2, .5, .5+np.sqrt(3/5)/2])
        weight = np.array([5/18, 4/9, 5/18])
        shape = np.column_stack((1-coordinate, coordinate))
        for group in self.groups:
            endpoints = group.facet_node_ids
            nodes = endpoints.ravel()
            n_edge = len(endpoints)
            endpoint_temperature_C = temperature_C[endpoints]
            # Origin: R04 mean fourth-power emission with independent endpoint derivatives.
            temperature_K = endpoint_temperature_C+273.15
            scale_temperature_K = temperature_K.max(axis=1)
            normalized = (temperature_K/scale_temperature_K[:, None]) @ shape.T
            mean_fourth = normalized**4 @ weight
            emission_temperature_C = scale_temperature_K*mean_fourth**.25-273.15
            emission_derivative = (normalized**3*weight) @ shape
            emission_derivative *= mean_fourth[:, None]**(-.75)
            # Local columns are endpoint occurrences, scattered with duplicate rows summed.
            interpolation = np.zeros((n_edge, 2*n_edge))
            derivative = np.zeros_like(interpolation)
            indices = np.arange(n_edge)
            interpolation[indices, 2*indices] = .5
            interpolation[indices, 2*indices+1] = .5
            derivative[indices, 2*indices] = emission_derivative[:, 0]
            derivative[indices, 2*indices+1] = emission_derivative[:, 1]
            radiation = closed_cavity_radiosity(group.edge_length_m, group.view_factors,
                                                emission_temperature_C, group.emissivity)
            convection = equilibrium_cavity_convection(
                group.edge_length_m, endpoint_temperature_C.mean(axis=1), group.h_conv_W_m2K)
            weighted_interpolation_m = interpolation.T*group.edge_length_m
            local_residual_W_m = weighted_interpolation_m @ (
                radiation.outward_flux_W_m2+convection.outward_flux_W_m2)
            local_tangent_W_mK = weighted_interpolation_m @ (
                radiation.tangent_W_m2K@derivative+convection.tangent_W_m2K@interpolation)
            correction_W_m, correction_tangent_W_mK = _edge_projection_correction(
                endpoint_temperature_C, group.edge_length_m, group.emissivity, group.h_conv_W_m2K)
            local_residual_W_m[0::2] += correction_W_m
            local_residual_W_m[1::2] -= correction_W_m
            for index in indices:
                local_tangent_W_mK[2*index, 2*index:2*index+2] += correction_tangent_W_mK[index]
                local_tangent_W_mK[2*index+1, 2*index:2*index+2] -= correction_tangent_W_mK[index]
            np.add.at(residual_W_m, nodes, local_residual_W_m)
            tangent_W_mK += coo_matrix((local_tangent_W_mK.ravel(),
                (np.repeat(nodes, len(nodes)), np.tile(nodes, len(nodes)))),
                shape=tangent_W_mK.shape).tocsr()
            radiation_balances.append(radiation.balance_W_m)
            convection_balances.append(convection.balance_W_m)
        for contact in self.contacts:
            result = contact.evaluate(temperature_C)
            residual_W_m += result.residual_W_m
            tangent_W_mK += result.tangent_W_mK
            contact_balances.append(result.balance_W_m)
        inward, outgoing, net, opening_balance = (), (), (), ()
        if self.open_radiation is not None:
            opened = self.open_radiation.evaluate(temperature_C, self.opening_radiosity_W_m2)
            residual_W_m += opened.residual_W_m
            tangent_W_mK += opened.tangent_W_mK
            inward = opened.opening_inward_power_W_m
            outgoing = opened.opening_outgoing_power_W_m
            net = opened.opening_net_inward_power_W_m
            opening_balance = opened.group_balance_W_m
        tangent_W_mK.eliminate_zeros()
        if not np.isfinite(residual_W_m).all() or not np.isfinite(tangent_W_mK.data).all():
            raise ValueError("HT_FACET_NONFINITE")
        return _FacetAssembly(residual_W_m, tangent_W_mK, tuple(radiation_balances),
                              tuple(convection_balances), tuple(contact_balances),
                              inward, outgoing, net, opening_balance)


def prepare_facet_boundaries(
    mesh: ThermalMesh, boundary: _EdgeLawSet,
    cavity_facet_node_ids: list[ArrayLike], cavity_emissivity: list[ArrayLike],
    cavity_h_conv_W_m2K: list[ArrayLike],
    contact_specs: list[tuple[ArrayLike, ArrayLike, float]], *,
    open_facet_node_ids: list[ArrayLike] | None = None,
    open_emissivity: list[ArrayLike] | None = None,
    opening_radiosity_W_m2: ArrayLike | None = None,
    island_facet_node_ids: ArrayLike | None = None,
    island_aperture_edge_index: int | None = None,
    experimental_opening: bool = False,
    experimental_matching_pairs: tuple | None = None,
    closed_geometry_provider: (
        _ClosedGeometryProvider | tuple[_ClosedGeometryProvider, _ClosedGeometryProvider] | None
    ) = None,
) -> _FacetBoundaries:
    """Admit oriented (n_edge,2) integer mesh rows, closing by local xy coordinates.

    Fixed float64 emissivity (0,1] and h >=0 W/m2K per facet.
    Actual G1 disabled rows only. Contact specifications use declared edge row arrays.
    Open groups are explicit solid chains with one constant prescribed diffuse source each.
    No automatic inference of contact, opening convection, tying or mesh mutation support.
    """
    if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
        raise ValueError("HT_FACET_MESH_AND_G1")
    if tuple(edge[1] for edge in boundary._edges) != tuple(map(tuple, mesh.boundary_edge_nodes)):
        raise ValueError("HT_FACET_G1_BINDING")
    if not len(cavity_facet_node_ids) == len(cavity_emissivity) == len(cavity_h_conv_W_m2K):
        raise ValueError("HT_FACET_GROUP_COUNT")
    has_island = island_facet_node_ids is not None
    island_open = island_aperture_edge_index is not None
    if island_open and (
        not has_island or type(island_aperture_edge_index) is not int
        or island_aperture_edge_index < 0 or experimental_opening
        or open_facet_node_ids is not None or open_emissivity is not None
        or opening_radiosity_W_m2 is None
    ):
        raise ValueError("HT_FACET_R10_APERTURE_SCOPE")
    has_experimental_contact = experimental_matching_pairs is not None
    if has_experimental_contact and (closed_geometry_provider is None or has_island):
        raise ValueError("HT_FACET_PROVIDER_CONTACT_SCOPE")
    open_inputs = (open_facet_node_ids, open_emissivity, opening_radiosity_W_m2)
    has_open_inputs = any(value is not None for value in open_inputs)
    if experimental_opening and (
        closed_geometry_provider is None or has_island
        or any(value is None for value in open_inputs) or len(open_facet_node_ids) != 1
    ):
        raise ValueError("HT_FACET_PROVIDER_OPEN_SCOPE")
    if has_island and (
        type(closed_geometry_provider) is not _ClosedGeometryProvider
        or len(cavity_facet_node_ids) != 1
    ):
        raise ValueError("HT_FACET_PROVIDER_ISLAND_SCOPE")
    if has_island:
        from ..cavity.island_validation import require_island_dependencies

        require_island_dependencies()
    group_inputs = zip(cavity_facet_node_ids, cavity_emissivity, cavity_h_conv_W_m2K,
                       strict=True)
    if closed_geometry_provider is not None:
        providers = (
            closed_geometry_provider
            if type(closed_geometry_provider) is tuple
            else (closed_geometry_provider,)
        )
        if (
            (contact_specs and not has_experimental_contact)
            or (has_open_inputs and not (experimental_opening or island_open))
            or not 1 <= len(providers) == len(cavity_facet_node_ids) <= 2
        ):
            raise ValueError("HT_FACET_PROVIDER_CLOSED_SCOPE")
        for provider in providers:
            if (
                type(provider) is not _ClosedGeometryProvider
                or type(provider.receiver_sha256) is not str
                or re.fullmatch(r"[0-9a-f]{64}", provider.receiver_sha256) is None
                or type(provider.provider_id) is not str
                or not provider.provider_id
                or not callable(provider.evaluate)
            ):
                raise ValueError("HT_FACET_PROVIDER_BINDING")
        closed = tuple(
            (
                _freeze_node_rows(rows, "HT_FACET_NODE_ROWS"),
                _immutable_snapshot(_real_array(eps, "FACET_EMISSIVITY")),
                _immutable_snapshot(_real_array(h, "FACET_CONVECTION")),
            )
            for rows, eps, h in group_inputs
        )
        island = (
            _freeze_node_rows(island_facet_node_ids, "HT_FACET_NODE_ROWS") if has_island else None
        )
        opening = None
        if experimental_opening or island_open:
            opening = _CavityOpeningInput(
                () if island_open else tuple(
                    _freeze_node_rows(rows, "HT_CAV_OPEN_FACET_ROWS")
                    for rows in open_facet_node_ids
                ),
                () if island_open else tuple(
                    _immutable_snapshot(_real_array(eps, "OPEN_EMISSIVITY"))
                    for eps in open_emissivity
                ),
                _immutable_snapshot(_real_array(opening_radiosity_W_m2, "FACET_OPEN_SOURCE")),
            )
        explicit = _FacetPreparationInput(
            mesh, boundary, closed, island, island_aperture_edge_index, opening,
            _freeze_contact_input(contact_specs, experimental_matching_pairs)
            if has_experimental_contact else None,
            providers, _closed_mesh_digest(mesh), _data_seal(mesh), _data_seal(boundary),
        )
        # Phase A consumes only the captured input; no caller-owned lists are used below.
        return _assemble_facet_boundaries(mesh, boundary, explicit=explicit)
    return _assemble_facet_boundaries(
        mesh, boundary, group_inputs, contact_specs, open_inputs,
    )


def _assemble_facet_boundaries(
    mesh, boundary, group_inputs=(), contact_specs=(), open_inputs=(None, None, None), *,
    explicit: _FacetPreparationInput | None = None,
):
    open_facet_node_ids, open_emissivity, opening_radiosity_W_m2 = open_inputs
    island_facet_node_ids = island_aperture_edge_index = None
    experimental_matching_pairs = None
    if explicit is not None:
        mesh, boundary = explicit.mesh, explicit.boundary
        group_inputs = explicit.closed_groups
        island_facet_node_ids = explicit.island
        island_aperture_edge_index = explicit.island_aperture_index
        if explicit.opening is not None:
            opening_radiosity_W_m2 = explicit.opening.source_W_m2
            if island_aperture_edge_index is None:
                open_facet_node_ids = explicit.opening.facets
                open_emissivity = explicit.opening.emissivity
        if explicit.contact is not None:
            contact_specs = explicit.contact.finite
            experimental_matching_pairs = explicit.contact.perfect
    has_island = island_facet_node_ids is not None
    island_open = island_aperture_edge_index is not None
    admitted = []
    facet_count = 0
    lookup = {tuple(sorted(pair)): index for index, pair in enumerate(mesh.boundary_edge_nodes)}
    owners: list[str | None] = [None]*mesh.n_edge
    groups, partitions, contacts = [], [], []
    solid_triangles_m = mesh.node_loc_xy_m[mesh.tri_nodes]

    def claim(edge_ids, owner):
        for edge_idx in edge_ids:
            if owners[edge_idx] is not None:
                raise ValueError("HT_FACET_DUPLICATE_OWNERSHIP")
            if boundary._edges[edge_idx][2] != "disabled":
                raise ValueError("HT_FACET_EXTERNAL_CONFLICT")
            owners[edge_idx] = owner

    for group_idx, (endpoints, emissivity, h_conv_W_m2K) in enumerate(group_inputs):
        rings = (endpoints, island_facet_node_ids) if has_island else (endpoints,)
        nodes, ring_vertices = [], []
        for ring in rings:
            rows = np.asarray(ring)
            if (rows.ndim != 2 or rows.shape[1] != 2 or len(rows) < 3
                    or rows.dtype.kind not in "iu" or np.any(rows < 0)
                    or np.any(rows >= mesh.n_node)):
                raise ValueError("HT_FACET_NODE_ROWS")
            if explicit is not None:
                facet_count += len(rows)
                if facet_count > _MAX_EDGE:
                    raise ValueError("HT_FACET_PROVIDER_FACET_LIMIT")
            points_m = mesh.node_loc_xy_m[rows]
            extent_m = float(np.ptp(points_m.reshape(-1, 2), axis=0).max())
            gap_m = np.max(np.abs(points_m[:, 1] - np.roll(points_m[:, 0], -1, axis=0)))
            if extent_m <= 0 or gap_m > 1e-10 * extent_m:
                raise ValueError("HT_FACET_DIRECTION_OR_CLOSURE")
            if has_island and not np.array_equal(rows[:, 1], np.roll(rows[:, 0], -1)):
                raise ValueError("HT_FACET_ISLAND_NODE_CHAIN")
            nodes.append(rows)
            ring_vertices.append(points_m[:, 0])
        endpoints = _immutable_snapshot(np.concatenate(nodes)) if has_island else nodes[0]
        if island_open and island_aperture_edge_index >= len(nodes[0]):
            raise ValueError("HT_FACET_R10_APERTURE_INDEX")
        real = np.ones(len(endpoints), dtype=bool)
        if island_open:
            real[island_aperture_edge_index] = False
        try:
            edge_ids = np.full(len(endpoints), -1, dtype=np.int64)
            edge_ids[real] = [lookup[tuple(sorted(pair))] for pair in endpoints[real]]
        except KeyError as exc:
            raise ValueError("HT_FACET_UNDECLARED_EDGE") from exc
        claim(edge_ids[real], f"open:{group_idx}" if island_open else f"cavity:{group_idx}")
        if has_island:
            # The R10 geometry-only audit handles outer-minus-solid-island admission.
            vertices_m = np.concatenate(ring_vertices)
        else:
            vertices_m = ring_vertices[0]
            partition_m = _partition_polygon(vertices_m)
            if _overlap_partition(partition_m, solid_triangles_m):
                raise ValueError("HT_FACET_SOLID_OVERLAP")
            if any(_overlap_partition(partition_m, other_m) for other_m in partitions):
                raise ValueError("HT_FACET_GROUP_OVERLAP")
            partitions.append(partition_m)
        if island_open:
            line_m = mesh.node_loc_xy_m[endpoints]
            expected_lengths_m = np.linalg.norm(line_m[:, 1] - line_m[:, 0], axis=1)
            expected_lengths_m[real] = mesh.edge_length_m[edge_ids[real]]
        else:
            expected_lengths_m = mesh.edge_length_m[edge_ids]
        if explicit is None:
            edge_length_m, view_factors = visible_cavity_view_factors(vertices_m)
            if not np.allclose(edge_length_m, expected_lengths_m, rtol=1e-10, atol=0):
                raise ValueError("HT_FACET_LENGTH_MISMATCH")
        if explicit is None:
            emissivity = _real_array(emissivity, "FACET_EMISSIVITY")
            h_conv_W_m2K = _real_array(h_conv_W_m2K, "FACET_CONVECTION")
        else:
            edge_ids = _immutable_snapshot(edge_ids)
        if (emissivity.shape != expected_lengths_m.shape or np.any(emissivity <= 0)
                or np.any(emissivity > 1)):
            raise ValueError("HT_FACET_EMISSIVITY_DOMAIN")
        if island_open and (np.any(h_conv_W_m2K) or emissivity[island_aperture_edge_index] != 1.):
            raise ValueError("HT_FACET_R10_APERTURE_LAW")
        if h_conv_W_m2K.shape != expected_lengths_m.shape or np.any(h_conv_W_m2K < 0):
            raise ValueError("HT_FACET_CONVECTION_DOMAIN")
        if explicit is None:
            endpoints, edge_ids = map(_readonly, (endpoints, edge_ids))
            edge_length_m, view_factors = map(_readonly, (edge_length_m, view_factors))
            emissivity, h_conv_W_m2K = map(_readonly, (emissivity, h_conv_W_m2K))
            groups.append(_FacetGroup(
                endpoints, edge_ids, edge_length_m, view_factors, emissivity, h_conv_W_m2K,
            ))
        else:
            provider = explicit.providers[group_idx]
            request = _ClosedGeometryRequest(
                explicit.mesh_sha256, provider.receiver_sha256, provider.provider_id,
                tuple(tuple(map(int, pair)) for pair in endpoints), tuple(map(int, edge_ids)),
                tuple(tuple(map(float, pair)) for pair in vertices_m),
                tuple(map(float, emissivity)), tuple(map(float, h_conv_W_m2K)),
                law_profile="r09-open-gray-prescribed" if island_open else "r09-closed-gray-fixed",
                ring_sizes=tuple(map(len, nodes)) if has_island else (),
                aperture_edge_index=island_aperture_edge_index,
            )
            admitted.append(_AdmittedClosedGroup(
                provider, request, endpoints, edge_ids, expected_lengths_m,
                emissivity, h_conv_W_m2K,
            ))
    if has_island:
        (group,) = admitted
        from ..cavity.island_validation import audit_island_geometry

        audit_island_geometry(mesh, boundary, group.request)
        if explicit.mesh_seal != _data_seal(mesh):
            raise ValueError("HT_FACET_PROVIDER_MESH_CHANGED")
        if explicit.boundary_seal != _data_seal(boundary):
            raise ValueError("HT_FACET_PROVIDER_BOUNDARY_CHANGED")

    open_radiation = None
    source_W_m2 = _immutable_snapshot(np.empty(0))
    open_island_request = None
    if island_open:
        source_W_m2 = opening_radiosity_W_m2
        if source_W_m2.shape != (1,) or np.any(source_W_m2 < 0):
            raise ValueError("HT_FACET_OPEN_SOURCE_DOMAIN")
    elif any(value is not None for value in (open_facet_node_ids, open_emissivity,
                                           opening_radiosity_W_m2)):
        if (open_facet_node_ids is None or open_emissivity is None
                or opening_radiosity_W_m2 is None):
            raise ValueError("HT_FACET_OPEN_INCOMPLETE")
        source_W_m2 = (
            _real_array(opening_radiosity_W_m2, "FACET_OPEN_SOURCE")
            if explicit is None else opening_radiosity_W_m2
        )
        if source_W_m2.shape != (len(open_facet_node_ids),) or np.any(source_W_m2 < 0):
            raise ValueError("HT_FACET_OPEN_SOURCE_DOMAIN")
        if explicit is not None:
            rows = np.asarray(open_facet_node_ids[0])
            if rows.ndim and facet_count + len(rows) + 1 > _MAX_EDGE:
                raise ValueError("HT_FACET_PROVIDER_FACET_LIMIT")
        open_radiation = prepare_open_facet_boundaries(mesh, boundary, open_facet_node_ids,
                                                      open_emissivity)
        if explicit is not None:
            frozen = []
            for group in open_radiation.groups:
                frozen.append(replace(group, **{
                    field.name: _immutable_snapshot(value)
                    for field in fields(group)
                    if isinstance(value := getattr(group, field.name), np.ndarray)
                }))
            open_radiation = _OpenRadiationBoundaries(mesh.n_node, tuple(frozen))
        apertures = []
        for group_idx, group in enumerate(open_radiation.groups):
            claim(group.boundary_edge_ids, f"open:{group_idx}")
            polygon_m = mesh.node_loc_xy_m[group.vertex_node_ids]
            partition_m = _partition_polygon(polygon_m)
            if any(_overlap_partition(partition_m, other_m) for other_m in partitions):
                raise ValueError("HT_FACET_GROUP_OVERLAP")
            partitions.append(partition_m)
            opening = group.opening_edge_idx
            a_m, b_m = polygon_m[[opening, (opening+1) % len(polygon_m)]]
            length_m = group.edge_length_m[opening]
            direction = (b_m-a_m)/length_m
            for other_m in apertures:
                relative = (other_m-a_m)/length_m
                along = relative @ direction
                normal = relative @ np.array([-direction[1], direction[0]])
                overlap = min(along.max(), 1.)-max(along.min(), 0.)
                if np.max(np.abs(normal)) <= 1e-12 and overlap > 1e-12:
                    raise ValueError("HT_FACET_SHARED_APERTURE")
            apertures.append(np.array([a_m, b_m]))
    for contact_idx, (side_a, side_b, conductance_W_m2K) in enumerate(contact_specs):
        contact = prepare_contact_interface(mesh, boundary, side_a, side_b, conductance_W_m2K)
        claim(np.r_[contact.side_a_edge_ids, contact.side_b_edge_ids], f"contact:{contact_idx}")
        contacts.append(contact)
    admitted_contact = None
    if experimental_matching_pairs is not None:
        # Reuse matching validation for the finite interfaces without applying a constraint.
        # The native finite-contact path still admits its existing nonmatching partitions.
        prepare_matching_contact_constraint(
            mesh, boundary, [(side_a, side_b) for side_a, side_b, _ in contact_specs],
            occupied_edge_ids=np.empty(0, dtype=np.int64),
        )
        matching = prepare_matching_contact_constraint(
            mesh, boundary, experimental_matching_pairs,
            occupied_edge_ids=np.array(
                [i for i, owner in enumerate(owners) if owner is not None], dtype=np.int64
            ),
        )
        admitted_contact = _AdmittedContact(
            matching,
            tuple((tuple(map(int, a)), tuple(map(int, b))) for a, b in experimental_matching_pairs),
            tuple(float(conductance) for _, _, conductance in contact_specs),
        )

    # Finish admitting all groups before calling any provider or exposing a prepared network.
    for group in admitted:
        edge_length_m, view_factors = _provider_factors(group.provider, group.request)
        if explicit.mesh_seal != _data_seal(mesh):
            raise ValueError("HT_FACET_PROVIDER_MESH_CHANGED")
        if explicit.boundary_seal != _data_seal(boundary):
            raise ValueError("HT_FACET_PROVIDER_BOUNDARY_CHANGED")
        if not np.allclose(edge_length_m, group.expected_lengths_m, rtol=1e-10, atol=0):
            raise ValueError("HT_FACET_LENGTH_MISMATCH")
        if island_open:
            solid = np.flatnonzero(group.edge_ids >= 0)
            prepared = _OpenRadiationGroup(
                _immutable_snapshot(group.endpoints[:, 0]), _immutable_snapshot(solid),
                _immutable_snapshot(group.edge_ids[solid]), island_aperture_edge_index,
                edge_length_m, view_factors, _immutable_snapshot(group.emissivity[solid]),
                _immutable_snapshot(group.endpoints[solid]),
            )
            open_radiation = _OpenRadiationBoundaries(mesh.n_node, (prepared,))
            open_island_request = group.request
        else:
            groups.append(_FacetGroup(
                group.endpoints, group.edge_ids, edge_length_m, view_factors,
                group.emissivity, group.h_conv_W_m2K, group.request,
            ))
    return _FacetBoundaries(
        mesh.n_node, tuple(groups), tuple(contacts), tuple(owners),
        open_radiation, _readonly(source_W_m2) if explicit is None else source_W_m2,
        admitted_contact, open_island_request,
    )
