"""Create solver tables. H is reference-volume enthalpy in J/m3 relative to the reference knot."""

import numpy as np

from ..section import MaterialTable
from .steel_eurocode import _steel_properties, steel


def code_table(law, step_C=0.25, *, ambient_lower_C=None, ambient_extension="hold"):
    """Tabulate k and integrate capacity using Gauss-8 in each subinterval.
    The default range is 20 to 1200 C. H is piecewise linear with H(20 C) = 0.
    With ambient_lower_C in [0,20), hold uses the values at 20 C.
    steel_polynomial continues the first steel polynomials to that lower limit.
    Both are research assumptions outside the cited standard.
    """
    if type(ambient_extension) is not str or ambient_extension not in ("hold", "steel_polynomial"):
        raise ValueError("unknown ambient extension")
    if ambient_extension == "steel_polynomial" and (law is not steel or ambient_lower_C is None):
        raise ValueError("steel_polynomial requires steel and an explicit ambient_lower_C")
    if not np.isfinite(step_C) or not 0.05 <= step_C <= 5:
        raise ValueError("step range .05 to 5 C")
    t = np.unique(
        np.r_[
            np.linspace(20, 1200, int(np.ceil(1180 / step_C)) + 1),
            100,
            115,
            200,
            400,
            600,
            735,
            800,
            900,
        ]
    )
    x, w = np.polynomial.legendre.leggauss(8)
    mid = (t[1:] + t[:-1]) / 2
    half = np.diff(t) / 2
    _, rho, cp = law(mid[:, None] + half[:, None] * x)
    H = np.r_[0, np.cumsum(half * ((rho * cp) @ w))]
    k, rho, cp = law(t)
    cv = rho * cp
    if ambient_lower_C is not None:
        low = np.asarray(ambient_lower_C)
        if low.ndim or low.dtype.kind not in "fiu" or not 0 <= float(low) < 20:
            raise ValueError("ambient lower bound must be a finite scalar in [0,20) C")
        if ambient_extension == "steel_polynomial":
            # Research extrapolation of the first branches in steel_eurocode.py.
            # Integrate back from H(20 C) = 0 J/m3 to avoid subtracting large
            # primitives near the datum. Preserve all hot knots exactly.
            edges = np.linspace(float(low), 20.0, int(np.ceil((20.0 - float(low)) / step_C)) + 1)
            half = np.diff(edges) / 2
            points = edges[:-1, None] + half[:, None] * (1 + x)
            _, density, heat = _steel_properties(points)
            energy = half * ((density * heat) @ w)
            cold_k, density, heat = _steel_properties(edges[:-1])
            table = MaterialTable(
                np.r_[edges[:-1], t],
                np.r_[cold_k, k],
                np.r_[density * heat, cv],
                np.r_[-np.cumsum(energy[::-1])[::-1], H],
            )
            table._steel_options = (float(step_C), float(low), ambient_extension)
            return table
        # FD369 research assumption outside the code law. Keep the actual temperature.
        # H(T) - H(20) = integral_20^T Cv dT with constant Cv(20) below 20 C.
        t = np.r_[float(low), t]
        H = np.r_[(t[0] - 20.0) * cv[0], H]
        k = np.r_[k[0], k]
        cv = np.r_[cv[0], cv]
    table = MaterialTable(t, k, cv, H)
    if law is steel:
        lower = None if ambient_lower_C is None else float(low)
        table._steel_options = (float(step_C), lower, ambient_extension)
    return table


def supplied_table(temperature_C, k, rho, cp, *, source):
    """User measured protection/gap equivalent properties; no default product.
    Linear rho and cp interpolation integrated exactly per interval.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("property source required")
    t, k, rho, cp = [np.asarray(a, float) for a in (temperature_C, k, rho, cp)]
    if (
        t.ndim != 1
        or any(a.shape != t.shape or not np.isfinite(a).all() for a in (t, k, rho, cp))
        or len(t) < 2
        or np.any(np.diff(t) <= 0)
        or np.any(rho <= 0)
        or np.any(cp <= 0)
    ):
        raise ValueError("invalid supplied properties")
    # Exact integral of the product of two independently linear interpolants.
    # On [0,1], the squared linear bases integrate to 1/3 and their product to 1/6.
    H = np.r_[
        0,
        np.cumsum(
            np.diff(t)
            * (
                2 * rho[:-1] * cp[:-1]
                + rho[:-1] * cp[1:]
                + rho[1:] * cp[:-1]
                + 2 * rho[1:] * cp[1:]
            )
            / 6
        ),
    ]
    return MaterialTable(t, k, rho * cp, H)
