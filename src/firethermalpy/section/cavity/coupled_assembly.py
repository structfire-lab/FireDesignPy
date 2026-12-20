"""Closed cavity radiation and equilibrium-gas boundary assembly.

Origin: Independent linear-edge weak form using mesh.py and solver.py.
Wang (2010), Eqs. (1)-(9), DOI 10.1016/j.ijheatmasstransfer.2009.11.013,
provides the underlying diffuse-gray radiation equations.
Symbols: P is interpolation, L is edge length, T is temperature, and h is convection.
The Gauss emission mean and its derivative are independently derived.
This private candidate is not connected to the production solver.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csr_matrix

from ..mesh import ThermalMesh
from .assembly import _ClosedCavityBoundaries, _readonly, prepare_closed_cavity_boundaries
from .convection import equilibrium_cavity_convection
from .radiosity import _real_array, closed_cavity_radiosity


@dataclass(frozen=True, slots=True, eq=False)
class _CoupledCavityAssembly:
    residual_W_m: np.ndarray
    tangent_W_mK: csr_matrix
    group_radiation_balance_W_m: tuple[float, ...]
    group_convection_balance_W_m: tuple[float, ...]
    group_radiation_flux_W_m2: tuple[np.ndarray, ...]
    group_convection_flux_W_m2: tuple[np.ndarray, ...]
    group_gas_temperature_C: tuple[float | None, ...]


def _gauss_emission_temperature(temperature_C):
    """Equivalent uniform emission temperature and its nodal derivative on linear facets.

    Three Gauss points integrate the fourth-power polynomial exactly.
    Irradiation and subsequent residual projection remain constant-facet approximations.
    """
    # Origin: Independent integration of sigma times linear absolute temperature to power four.
    n_edge = len(temperature_C)
    coordinate = np.array([.5-np.sqrt(3/5)/2, .5, .5+np.sqrt(3/5)/2])
    weight = np.array([5/18, 4/9, 5/18])
    start_temperature_K = temperature_C + 273.15
    end_temperature_K = np.roll(start_temperature_K, -1)
    scale_temperature_K = np.maximum(start_temperature_K, end_temperature_K)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            normalized = ((start_temperature_K/scale_temperature_K)[:, None]*(1-coordinate)
                          + (end_temperature_K/scale_temperature_K)[:, None]*coordinate)
            mean_fourth = normalized**4 @ weight
            equivalent_temperature_K = scale_temperature_K * mean_fourth**.25
            factor = mean_fourth**(-.75)
            start_derivative = factor * (normalized**3 @ (weight*(1-coordinate)))
            end_derivative = factor * (normalized**3 @ (weight*coordinate))
    except FloatingPointError as exc:
        raise ValueError("HT_CAV_EMISSION_NUMERICS") from exc
    derivative = np.zeros((n_edge, n_edge))
    indices = np.arange(n_edge)
    derivative[indices, indices] = start_derivative
    derivative[indices, (indices+1) % n_edge] = end_derivative
    return equivalent_temperature_K-273.15, derivative


@dataclass(frozen=True, slots=True, eq=False)
class _CoupledCavityBoundaries:
    geometry: _ClosedCavityBoundaries
    group_h_conv_W_m2K: tuple[np.ndarray, ...]
    radiation_mode: str

    def evaluate(self, temperature_C: ArrayLike) -> _CoupledCavityAssembly:
        """Evaluate float64 nodal temperatures (n_node,) in C, zero-based mesh rows.

        Return outward residual (n_node,) W/m and CSR tangent (n_node, n_node) W/(m K).
        Group fluxes are (n_edge,) W/m2 in cyclic facet order, with scalar W/m balances.
        Gas temperature is scalar C or None per cavity.
        All results are per unit axial length where applicable.
        """
        temperature_C = _real_array(temperature_C, "NODAL_TEMPERATURE")
        if temperature_C.shape != (self.geometry.n_node,) or np.any(temperature_C <= -273.15):
            raise ValueError("HT_CAV_NODAL_TEMPERATURE_DOMAIN")
        residual_W_m = np.zeros(self.geometry.n_node)
        rows, columns, values = [], [], []
        group_radiation_balance_W_m, group_convection_balance_W_m = [], []
        group_gas_temperature_C = []
        group_radiation_flux_W_m2, group_convection_flux_W_m2 = [], []
        for group, h_conv_W_m2K in zip(self.geometry.groups, self.group_h_conv_W_m2K, strict=True):
            nodes = group.vertex_node_ids
            interpolation = group.interpolation
            nodal_temperature_C = temperature_C[nodes]
            surface_temperature_C = interpolation @ nodal_temperature_C
            emission_temperature_C, radiation_derivative = surface_temperature_C, interpolation
            if self.radiation_mode == "gauss_emission":
                emission_temperature_C, radiation_derivative = _gauss_emission_temperature(
                    nodal_temperature_C
                )
            radiation = closed_cavity_radiosity(
                group.edge_length_m, group.view_factors, emission_temperature_C, group.emissivity
            )
            convection = equilibrium_cavity_convection(
                group.edge_length_m, surface_temperature_C, h_conv_W_m2K
            )
            # Origin: Independent linear-edge residual projection and chain rule.
            weighted_interpolation_m = interpolation.T * group.edge_length_m
            local_residual_W_m = weighted_interpolation_m @ (
                radiation.outward_flux_W_m2 + convection.outward_flux_W_m2
            )
            local_tangent_W_mK = weighted_interpolation_m @ (
                radiation.tangent_W_m2K @ radiation_derivative
                + convection.tangent_W_m2K @ interpolation
            )
            np.add.at(residual_W_m, nodes, local_residual_W_m)
            rows.append(np.repeat(nodes, len(nodes)))
            columns.append(np.tile(nodes, len(nodes)))
            values.append(local_tangent_W_mK.ravel())
            group_radiation_balance_W_m.append(radiation.balance_W_m)
            group_convection_balance_W_m.append(convection.balance_W_m)
            group_radiation_flux_W_m2.append(_readonly(radiation.outward_flux_W_m2))
            group_convection_flux_W_m2.append(_readonly(convection.outward_flux_W_m2))
            group_gas_temperature_C.append(convection.gas_temperature_C)
        tangent_W_mK = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(self.geometry.n_node, self.geometry.n_node),
        ).tocsr()
        tangent_W_mK.eliminate_zeros()
        if not (np.isfinite(residual_W_m).all() and np.isfinite(tangent_W_mK.data).all()):
            raise ValueError("HT_CAV_COUPLED_ASSEMBLY_FINITE")
        return _CoupledCavityAssembly(
            residual_W_m, tangent_W_mK,
            tuple(group_radiation_balance_W_m), tuple(group_convection_balance_W_m),
            tuple(group_radiation_flux_W_m2), tuple(group_convection_flux_W_m2),
            tuple(group_gas_temperature_C),
        )


def prepare_coupled_cavity_boundaries(
    mesh: ThermalMesh, cavity_vertex_node_ids: list[ArrayLike],
    cavity_emissivity: list[ArrayLike], cavity_h_conv_W_m2K: list[ArrayLike], *,
    disabled_edge_ids: ArrayLike, radiation_mode: str = "midpoint",
) -> _CoupledCavityBoundaries:
    """Prepare closed geometry and immutable coefficients.

    Groups use zero-based node and boundary rows rather than persistent IDs.
    Emissivity and h are float64 (n_edge,) per group in cyclic order.
    h is nonnegative in W/(m2 K) and emissivity is in (0, 1].
    External ownership is caller-declared, not checked against production laws.
    """
    if not isinstance(radiation_mode, str) or radiation_mode not in ("midpoint", "gauss_emission"):
        raise ValueError("HT_CAV_RADIATION_MODE")
    geometry = prepare_closed_cavity_boundaries(
        mesh, cavity_vertex_node_ids, cavity_emissivity, disabled_edge_ids=disabled_edge_ids
    )
    if len(cavity_h_conv_W_m2K) != len(geometry.groups):
        raise ValueError("HT_CAV_CONVECTION_GROUP_COUNT")
    coefficients = []
    for group, coefficient in zip(geometry.groups, cavity_h_conv_W_m2K, strict=True):
        coefficient = _real_array(coefficient, "CONVECTION_COEFFICIENT")
        if coefficient.shape != group.edge_length_m.shape or np.any(coefficient < 0):
            raise ValueError("HT_CAV_CONVECTION_COEFFICIENT_DOMAIN")
        coefficients.append(_readonly(coefficient))
    return _CoupledCavityBoundaries(geometry, tuple(coefficients), radiation_mode)
