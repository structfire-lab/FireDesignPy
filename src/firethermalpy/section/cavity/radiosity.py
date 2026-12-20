"""Diffuse-gray radiation in a closed cavity.

Origin: Wang (2010), Section 2.1, Eqs. (1)-(9), pp. 998-999.
DOI: 10.1016/j.ijheatmasstransfer.2009.11.013.
Symbols: J is radiosity, G is irradiation, F is view factor, and T is temperature.
Wang uses inward-positive net flux, but this implementation uses outward-positive flux.
The tangent is independently derived with geometry and emissivity fixed.
The gas is transparent and nonparticipating, and the model is per unit axial length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

_STEFAN_BOLTZMANN_W_m2K4 = 5.670374419e-8
_MATRIX_TOLERANCE = 1e-8
_CONDITION_LIMIT = 1e10


@dataclass(frozen=True)
class _CavityRadiation:
    radiosity_W_m2: np.ndarray
    irradiation_W_m2: np.ndarray
    outward_flux_W_m2: np.ndarray
    tangent_W_m2K: np.ndarray
    balance_W_m: float


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"HT_CAV_{name}_TYPE")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"HT_CAV_{name}_FINITE")
    return array


def closed_cavity_radiosity(
    edge_length_m: ArrayLike,
    view_factors: ArrayLike,
    temperature_C: ArrayLike,
    emissivity: ArrayLike,
) -> _CavityRadiation:
    """Evaluate fixed-emissivity closed enclosure radiation and its exact tangent.

    Inputs convert to float64, with lengths in m, temperature_C in C, and emissivity
    dimensionless, all (n_edge,) in zero-based facet order.
    Temperature is the surface_temperature_C level, strictly above absolute zero.
    View factors have shape (n_edge, n_edge), rows emit and columns receive.
    Flat facets have uniform temperature and 0 < emissivity <= 1.
    Flux outputs are (n_edge,) W/m2, outward-positive.
    The tangent is (n_edge, n_edge) W/(m2 K), flux row and temperature column.
    Balance is a scalar W/m per axial length, not an area flux.
    The input matrix is checked but not repaired or certified for visibility.
    """
    edge_length_m = _real_array(edge_length_m, "LENGTH")
    view_factors = _real_array(view_factors, "VIEW_FACTOR")
    temperature_C = _real_array(temperature_C, "TEMPERATURE")
    emissivity = _real_array(emissivity, "EMISSIVITY")
    if edge_length_m.ndim != 1 or len(edge_length_m) < 2:
        raise ValueError("HT_CAV_LENGTH_SHAPE")
    n_edge = len(edge_length_m)
    if (view_factors.shape != (n_edge, n_edge) or temperature_C.shape != (n_edge,)
            or emissivity.shape != (n_edge,)):
        raise ValueError("HT_CAV_RADIATION_SHAPE")
    if np.any(edge_length_m <= 0):
        raise ValueError("HT_CAV_LENGTH_RANGE")
    if np.any((emissivity <= 0) | (emissivity > 1)):
        raise ValueError("HT_CAV_EMISSIVITY_RANGE")
    temperature_K = temperature_C + 273.15
    if np.any(temperature_K <= 0):
        raise ValueError("HT_CAV_TEMPERATURE_RANGE")
    if (np.any((view_factors < 0) | (view_factors > 1))
            or np.any(np.diag(view_factors) != 0)):
        raise ValueError("HT_CAV_VIEW_FACTOR_RANGE")
    if np.max(np.abs(view_factors.sum(axis=1) - 1)) > _MATRIX_TOLERANCE:
        raise ValueError("HT_CAV_VIEW_FACTOR_CLOSURE")
    normalized_length = edge_length_m / np.max(edge_length_m)
    normalized_exchange_length = normalized_length[:, None] * view_factors
    if (np.max(np.abs(normalized_exchange_length - normalized_exchange_length.T))
            > _MATRIX_TOLERANCE):
        raise ValueError("HT_CAV_VIEW_FACTOR_RECIPROCITY")
    identity = np.eye(n_edge, dtype=np.float64)
    # Origin: Wang (2010), Eqs. (1)-(9), multiple diffuse reflections.
    reflection_matrix = identity - (1 - emissivity[:, None]) * view_factors
    try:
        condition_number = np.linalg.cond(reflection_matrix)
        if not np.isfinite(condition_number) or condition_number > _CONDITION_LIMIT:
            raise ValueError("HT_CAV_RADIOSITY_CONDITION")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            emitted_W_m2 = emissivity * _STEFAN_BOLTZMANN_W_m2K4 * temperature_K**4
            # Origin: Independent differentiation at fixed geometry and emissivity.
            emitted_tangent_W_m2K = (
                4 * emissivity * _STEFAN_BOLTZMANN_W_m2K4 * temperature_K**3
            )
            right_hand_side = np.column_stack((emitted_W_m2, np.diag(emitted_tangent_W_m2K)))
            solution = np.linalg.solve(reflection_matrix, right_hand_side)
            radiosity_W_m2 = solution[:, 0]
            irradiation_W_m2 = view_factors @ radiosity_W_m2
            outward_flux_W_m2 = radiosity_W_m2 - irradiation_W_m2
            tangent_W_m2K = (identity - view_factors) @ solution[:, 1:]
            balance_W_m = float(edge_length_m @ outward_flux_W_m2)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("HT_CAV_RADIOSITY_NUMERICS") from exc
    if not all(np.all(np.isfinite(value)) for value in (
        radiosity_W_m2, irradiation_W_m2, outward_flux_W_m2, tangent_W_m2K, balance_W_m
    )):
        raise ValueError("HT_CAV_RADIOSITY_FINITE")
    return _CavityRadiation(
        radiosity_W_m2, irradiation_W_m2, outward_flux_W_m2, tangent_W_m2K, balance_W_m
    )
