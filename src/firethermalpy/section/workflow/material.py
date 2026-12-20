"""SI input for sampled reference-volume enthalpy in the private TRI3 workflow.

The solver interpolates the stored H knots linearly.
For primitive inputs, Simpson integration of two linear factors is exact per interval.
The existing FD10 kernel path remains separate.
"""

import numpy as np

from ..material_table import MaterialTable


def _column(values, shape=None):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or a.ndim != 1 or (shape is not None and a.shape != shape):
        raise ValueError("expected a real vector on the material grid")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite material data")
    return a


def sampled_material(
    temperature_C,
    conductivity_W_mK,
    *,
    density_kg_m3=None,
    specific_heat_J_kgK=None,
    volumetric_heat_capacity_J_m3K=None,
    enthalpy_J_m3=None,
    reference_C=20.0,
):
    """Choose exactly one storage law on a common grid containing the reference knot."""
    t = _column(temperature_C)
    k = _column(conductivity_W_mK, t.shape)
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("increasing temperature grid required")
    if type(reference_C) not in (int, float) or reference_C not in t:
        raise ValueError("missing reference temperature knot")
    ref = np.flatnonzero(t == reference_C).item()
    primitive = density_kg_m3 is not None or specific_heat_J_kgK is not None
    if sum((primitive, volumetric_heat_capacity_J_m3K is not None, enthalpy_J_m3 is not None)) != 1:
        raise ValueError("choose one storage authority")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if enthalpy_J_m3 is not None:
            h = _column(enthalpy_J_m3, t.shape)
            slopes = np.diff(h) / np.diff(t)
            cv = np.r_[slopes, slopes[-1]]
        else:
            if primitive:
                rho = _column(density_kg_m3, t.shape)
                cp = _column(specific_heat_J_kgK, t.shape)
                if np.any(rho <= 0) or np.any(cp <= 0):
                    raise ValueError("positive density and specific heat required")
                cv = rho * cp
                middle = (rho[:-1] + rho[1:]) * (cp[:-1] + cp[1:])
                increments = np.diff(t) * (cv[:-1] + middle + cv[1:]) / 6
            else:
                cv = _column(volumetric_heat_capacity_J_m3K, t.shape)
                increments = np.diff(t) * (cv[:-1] + cv[1:]) / 2
            h = np.r_[0.0, np.cumsum(increments)]
        return MaterialTable(t, k, cv, h - h[ref])
