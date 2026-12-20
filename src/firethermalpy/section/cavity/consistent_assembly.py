"""Consistent linear-edge projection with piecewise-constant cavity irradiation.

Origin: Independent weak-form derivation from linear edge shape functions.
Wang (2010), Section 2.1, Eqs. (1)-(9), DOI 10.1016/j.ijheatmasstransfer.2009.11.013,
provides diffuse-gray exchange, not the projection formula.
Symbols: N is edge shape function, L is length, T is temperature, h is convection,
and epsilon is emissivity. Three Gauss points integrate degree-five emission moments.
No production linkage. Irradiation and radiosity remain facet-average approximations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix

from ..mesh import ThermalMesh
from .coupled_assembly import (
    _CoupledCavityAssembly,
    _CoupledCavityBoundaries,
    prepare_coupled_cavity_boundaries,
)
from .radiosity import _real_array, _STEFAN_BOLTZMANN_W_m2K4


def _edge_projection_correction(
    endpoint_temperature_C: np.ndarray, edge_length_m: np.ndarray,
    emissivity: np.ndarray, h_conv_W_m2K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return start-node corrections (n_edge,) W/m and (n_edge,2) W/(m K).

    Float64 endpoint temperatures (n_edge,2) in C, ordered start/end in local xy.
    Lengths (n_edge,) m, emissivity dimensionless, and h W/(m2 K) are fixed.
    End-node corrections are the negatives of the start-node corrections.
    Inputs are validated by the owning cavity evaluation.
    """
    coordinate = np.array([.5-np.sqrt(3/5)/2, .5, .5+np.sqrt(3/5)/2])
    weight = np.array([5/18, 4/9, 5/18])
    shape = np.column_stack((1-coordinate, coordinate))
    centered_weight = weight*(shape[:, 0]-.5)
    # Origin: Independent moment of N_start minus one half, with constant irradiation.
    # Constant gas and irradiation terms integrate to zero in this correction.
    with np.errstate(over="raise", invalid="raise"):
        temperature_K = (endpoint_temperature_C+273.15) @ shape.T
        emission_factor_W_m2K4 = emissivity*_STEFAN_BOLTZMANN_W_m2K4
        emission_W_m2 = emission_factor_W_m2K4[:, None]*(
            temperature_K**4-(endpoint_temperature_C[:, :1]+273.15)**4
        )
        convection_W_m2 = h_conv_W_m2K[:, None]*(
            (endpoint_temperature_C-endpoint_temperature_C[:, :1]) @ shape.T
        )
        correction_W_m = edge_length_m*((emission_W_m2+convection_W_m2) @ centered_weight)
        # Origin: Differentiate the same integrated moment at fixed coefficients.
        derivative_W_m2K = (4*emission_factor_W_m2K4[:, None]*temperature_K**3
                            + h_conv_W_m2K[:, None])
        tangent_W_mK = edge_length_m[:, None]*(
            (derivative_W_m2K*centered_weight) @ shape
        )
    return correction_W_m, tangent_W_mK


@dataclass(frozen=True, slots=True, eq=False)
class _ConsistentCavityBoundaries:
    base: _CoupledCavityBoundaries

    def evaluate(self, temperature_C: ArrayLike) -> _CoupledCavityAssembly:
        """Evaluate float64 nodal C (n_node,), zero-based mesh rows, above absolute zero.

        Return outward residual (n_node,) W/m and CSR tangent (n_node,n_node) W/(m K).
        Facet diagnostics remain averages in cyclic order, not pointwise heat fluxes.
        """
        temperature_C = _real_array(temperature_C, "NODAL_TEMPERATURE")
        result = self.base.evaluate(temperature_C)
        residual_W_m = result.residual_W_m.copy()
        rows, columns, values = [], [], []
        for group, h_conv_W_m2K in zip(
            self.base.geometry.groups, self.base.group_h_conv_W_m2K, strict=True
        ):
            start_node_idx = group.vertex_node_ids
            end_node_idx = np.roll(start_node_idx, -1)
            endpoints = np.column_stack((start_node_idx, end_node_idx))
            try:
                correction_W_m, tangent_W_mK = _edge_projection_correction(
                    temperature_C[endpoints], group.edge_length_m, group.emissivity, h_conv_W_m2K
                )
            except FloatingPointError as exc:
                raise ValueError("HT_CAV_CONSISTENT_PROJECTION_NUMERICS") from exc
            np.add.at(residual_W_m, start_node_idx, correction_W_m)
            np.add.at(residual_W_m, end_node_idx, -correction_W_m)
            rows.extend((np.repeat(start_node_idx, 2), np.repeat(end_node_idx, 2)))
            columns.extend((endpoints.ravel(), endpoints.ravel()))
            values.extend((tangent_W_mK.ravel(), -tangent_W_mK.ravel()))
        tangent_W_mK = result.tangent_W_mK + coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=result.tangent_W_mK.shape,
        ).tocsr()
        tangent_W_mK.eliminate_zeros()
        if not (np.isfinite(residual_W_m).all() and np.isfinite(tangent_W_mK.data).all()):
            raise ValueError("HT_CAV_CONSISTENT_PROJECTION_FINITE")
        return replace(result, residual_W_m=residual_W_m, tangent_W_mK=tangent_W_mK)


def prepare_consistent_cavity_boundaries(
    mesh: ThermalMesh, cavity_vertex_node_ids: list[ArrayLike],
    cavity_emissivity: list[ArrayLike], cavity_h_conv_W_m2K: list[ArrayLike], *,
    disabled_edge_ids: ArrayLike,
) -> _ConsistentCavityBoundaries:
    """Prepare convex groups with fixed emissivity and convection.

    Each group takes (n_edge,) zero-based mesh node rows and float64 facet coefficients.
    Coordinates are local xy in m, emissivity in (0,1], and h nonnegative W/(m2 K).
    Disabled rows are zero-based declared boundary rows, not persistent IDs.
    Caller-declared external ownership is not a production boundary-law check.
    """
    return _ConsistentCavityBoundaries(prepare_coupled_cavity_boundaries(
        mesh, cavity_vertex_node_ids, cavity_emissivity, cavity_h_conv_W_m2K,
        disabled_edge_ids=disabled_edge_ids, radiation_mode="gauss_emission",
    ))
