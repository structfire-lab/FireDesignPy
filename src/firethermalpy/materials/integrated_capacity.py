"""Opt-in linear heat capacity and its exact integral; legacy table unchanged."""

import numpy as np

from ..section import MaterialTable


class IntegratedCapacityTable(MaterialTable):
    """Volumetric SI; enthalpy relative to first knot; no explicit H override."""

    def __init__(self, temperature_C, conductivity=None, capacity=None, enthalpy=None, **kwargs):
        if enthalpy is not None or kwargs.get("enthalpy_J_m3") is not None:
            raise ValueError("explicit enthalpy belongs to MaterialTable")
        super().__init__(temperature_C, conductivity, capacity, **kwargs)

    @classmethod
    def from_thermal_property_table(cls, table):
        raise TypeError("use MaterialTable.from_thermal_property_table for kernel data")

    # Local identity dH/dT = Cv. For linear Cv each complete or partial interval
    # integrates exactly by its endpoint mean times signed temperature change.
    def trial_enthalpy_change(self, accepted_temperature_C, trial_temperature_C):
        """Integrate the same linear capacity used by at() on each crossed interval."""
        old = np.asarray(accepted_temperature_C, dtype=float)
        new = np.asarray(trial_temperature_C, dtype=float)
        if old.shape != new.shape:
            raise ValueError("accepted and trial temperature shapes must match")
        self.at(old)
        self.at(new)
        low, high = np.minimum(old, new), np.maximum(old, new)
        integral = np.zeros_like(old)
        # The trapezoid integrates a linear volumetric capacity exactly.
        for left, right in zip(self.temperature_C[:-1], self.temperature_C[1:], strict=True):
            a, b = np.clip(low, left, right), np.clip(high, left, right)
            ca = np.interp(a, self.temperature_C, self.capacity)
            cb = np.interp(b, self.temperature_C, self.capacity)
            integral += (b - a) * (0.5 * ca + 0.5 * cb)
        return np.where(old <= new, integral, -integral)

    def trial_secant_capacity(self, accepted_temperature_C, trial_temperature_C):
        delta_h = self.trial_enthalpy_change(accepted_temperature_C, trial_temperature_C)
        delta_t = np.asarray(trial_temperature_C, dtype=float) - accepted_temperature_C
        return np.divide(
            delta_h, delta_t, out=np.array(self.at(accepted_temperature_C)[1]), where=delta_t != 0
        )

    def at(self, temperature_C=None, *, t=None):
        if t is not None and temperature_C is not None:
            raise TypeError("supply only one temperature")
        t = temperature_C if t is None else t
        t = np.asarray(t, float)
        g = self.temperature_C
        if not np.isfinite(t).all() or np.any(t < g[0]) or np.any(t > g[-1]):
            raise ValueError("material temperature outside table")
        j = np.clip(np.searchsorted(g, t, side="right") - 1, 0, len(g) - 2)
        w = g[j + 1] - g[j]
        x = t - g[j]
        dk = (self.conductivity[j + 1] - self.conductivity[j]) / w
        dc = (self.capacity[j + 1] - self.capacity[j]) / w
        k = self.conductivity[j] + dk * x
        c = self.capacity[j] + dc * x
        H = self.enthalpy[j] + x * (self.capacity[j] + 0.5 * dc * x)
        return k, c, H, dk, c
