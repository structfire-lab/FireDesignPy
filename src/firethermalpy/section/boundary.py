"""Thermal boundary conditions on exposed section edges."""
from __future__ import annotations

import numpy as np

ABSOLUTE_ZERO_C = -273.15


def _finite(*arrays: object) -> bool:
    return all(np.isfinite(np.asarray(value)).all() for value in arrays)


class RobinRadiation:
    """Convection and radiation data for exposed edges.

    Positional order is unchanged. Legacy keyword names ``gas_C``, ``radiant_C`` and ``h``
    remain accepted; revision-3 names are used internally.
    """

    def __init__(self, gas_temperature_C=None, radiation_temperature_C=None,
                 h_conv_W_m2K=25.0, emissivity=0.7, **legacy):
        if "gas_C" in legacy:
            if gas_temperature_C is not None:
                raise TypeError("both gas_temperature_C and gas_C were supplied")
            gas_temperature_C = legacy.pop("gas_C")
        if "radiant_C" in legacy:
            if radiation_temperature_C is not None:
                raise TypeError("both radiation_temperature_C and radiant_C were supplied")
            radiation_temperature_C = legacy.pop("radiant_C")
        if "h" in legacy:
            if h_conv_W_m2K != 25.0:
                raise TypeError("both h_conv_W_m2K and h were supplied")
            h_conv_W_m2K = legacy.pop("h")
        if legacy:
            raise TypeError(f"unexpected RobinRadiation keyword(s): {', '.join(sorted(legacy))}")
        if gas_temperature_C is None or radiation_temperature_C is None:
            raise TypeError("gas and radiation temperatures are required")
        self.gas_temperature_C = gas_temperature_C
        self.radiation_temperature_C = radiation_temperature_C
        self.h_conv_W_m2K = h_conv_W_m2K
        self.emissivity = emissivity

    gas_C = property(lambda self: self.gas_temperature_C)
    radiant_C = property(lambda self: self.radiation_temperature_C)
    h = property(lambda self: self.h_conv_W_m2K)

    def arrays(self, n_edge: int, time_s: float):
        def per_edge(value):
            raw = value(time_s) if callable(value) else value
            output = np.broadcast_to(np.asarray(raw, dtype=float), (n_edge,)).copy()
            if not _finite(output):
                raise ValueError("boundary values must be finite")
            return output

        gas, radiant, h_conv, emissivity = (
            per_edge(value) for value in (
                self.gas_temperature_C, self.radiation_temperature_C,
                self.h_conv_W_m2K, self.emissivity,
            )
        )
        if np.any(gas < ABSOLUTE_ZERO_C) or np.any(radiant < ABSOLUTE_ZERO_C):
            raise ValueError("boundary temperatures below absolute zero")
        if np.any(h_conv < 0.0) or np.any(emissivity < 0.0) or np.any(emissivity > 1.0):
            raise ValueError("convection coefficient must be >= 0 and emissivity within 0..1")
        return gas, radiant, h_conv, emissivity
