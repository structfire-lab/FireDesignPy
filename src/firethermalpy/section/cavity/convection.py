"""Equilibrium-gas convection in a closed cavity.

Origin: Independent derivation from the steady cavity gas energy balance.
Franssen and Gernay (2017), Section 3.1, discusses negligible gas heat capacity.
DOI: 10.1108/JSFE-07-2016-0010.
Nguyen and Kohno (2023), DOI 10.1016/j.firesaf.2023.103876, is a distinct
prescribed gas temperature model and is not implemented here.
Symbols: h is convection coefficient, L is length, T is temperature.
Fixed h and zero gas storage are assumed, without gas conduction or mass exchange.
Surface area per unit axial length reduces to edge length in the local xy plane.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .radiosity import _real_array


@dataclass(frozen=True, slots=True, eq=False)
class _CavityConvection:
    gas_temperature_C: float | None
    outward_flux_W_m2: np.ndarray
    tangent_W_m2K: np.ndarray
    balance_W_m: float


def equilibrium_cavity_convection(
    edge_length_m: ArrayLike, temperature_C: ArrayLike, h_conv_W_m2K: ArrayLike,
) -> _CavityConvection:
    """Eliminate a zero-capacity gas node with fixed, nonnegative facet coefficients.

    All inputs are float64 (n_edge,) in zero-based facet order, not persistent IDs.
    Length is in m, surface temperature is in C, and h is W/(m2 K).
    Temperature must exceed absolute zero, lengths are positive, and h is nonnegative.
    Output flux is (n_edge,) W/m2 outward-positive and tangent is (n_edge, n_edge)
    W/(m2 K), with flux rows and temperature columns.
    Gas temperature is scalar C and balance is scalar W/m per axial length.
    All-zero coefficients return gas None and zero flux and tangent.
    """
    edge_length_m = _real_array(edge_length_m, "LENGTH")
    temperature_C = _real_array(temperature_C, "TEMPERATURE")
    h_conv_W_m2K = _real_array(h_conv_W_m2K, "CONVECTION_COEFFICIENT")
    if (edge_length_m.ndim != 1 or len(edge_length_m) < 2
            or temperature_C.shape != edge_length_m.shape
            or h_conv_W_m2K.shape != edge_length_m.shape):
        raise ValueError("HT_CAV_CONVECTION_SHAPE")
    if (np.any(edge_length_m <= 0) or np.any(temperature_C <= -273.15)
            or np.any(h_conv_W_m2K < 0)):
        raise ValueError("HT_CAV_CONVECTION_DOMAIN")
    n_edge = len(edge_length_m)
    active = h_conv_W_m2K > 0
    if not np.any(active):
        return _CavityConvection(None, np.zeros(n_edge), np.zeros((n_edge, n_edge)), 0.0)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Origin: Independent equilibrium gas balance, with h times edge length.
            conductance_W_mK = h_conv_W_m2K * edge_length_m
            if np.any(conductance_W_mK[active] <= 0):
                raise ValueError("HT_CAV_CONVECTION_WEIGHT_RESOLUTION")
            scaled = conductance_W_mK / conductance_W_mK.max()
            weight = scaled / scaled.sum()
            if np.any(weight[active] <= 0):
                raise ValueError("HT_CAV_CONVECTION_WEIGHT_RESOLUTION")
            # Shift by one active temperature to reduce cancellation at uniform temperature.
            reference_C = temperature_C[np.flatnonzero(active)[0]]
            delta_temperature_K = temperature_C - reference_C
            gas_delta_temperature_K = float(weight @ delta_temperature_K)
            gas_temperature_C = float(reference_C + gas_delta_temperature_K)
            outward_flux_W_m2 = h_conv_W_m2K * (delta_temperature_K - gas_delta_temperature_K)
            tangent_W_m2K = np.diag(h_conv_W_m2K) - np.outer(h_conv_W_m2K, weight)
            balance_W_m = float(edge_length_m @ outward_flux_W_m2)
    except FloatingPointError as exc:
        raise ValueError("HT_CAV_CONVECTION_NUMERICS") from exc
    if not all(np.all(np.isfinite(value)) for value in (
        gas_temperature_C, outward_flux_W_m2, tangent_W_m2K, balance_W_m
    )):
        raise ValueError("HT_CAV_CONVECTION_FINITE")
    return _CavityConvection(gas_temperature_C, outward_flux_W_m2, tangent_W_m2K, balance_W_m)
