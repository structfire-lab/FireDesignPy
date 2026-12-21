"""Section material tables with a legacy array path and an admitted float64 kernel path."""
from __future__ import annotations

import numpy as np

from ..thermal_properties import ThermalPropertyTable
from ..thermal_properties_float64 import Float64ThermalPropertyKernel

ABSOLUTE_ZERO_C = -273.15


def _finite(*arrays: object) -> bool:
    return all(np.isfinite(np.asarray(value)).all() for value in arrays)


class MaterialTable:
    """Piecewise-linear conductivity and storage table.

    The original positional order remains ``(temperature_C, conductivity, capacity,
    enthalpy=None)``. Revision-3 keyword names are also accepted. The old names remain
    read-only aliases for one minor version.
    """

    def __init__(self, temperature_C, conductivity=None, capacity=None, enthalpy=None, *,
                 conductivity_W_mK=None, volumetric_heat_capacity_J_m3K=None,
                 enthalpy_J_m3=None):
        if conductivity_W_mK is not None:
            if conductivity is not None:
                raise TypeError("both conductivity and conductivity_W_mK were supplied")
            conductivity = conductivity_W_mK
        if volumetric_heat_capacity_J_m3K is not None:
            if capacity is not None:
                raise TypeError("both capacity and volumetric_heat_capacity_J_m3K were supplied")
            capacity = volumetric_heat_capacity_J_m3K
        if enthalpy_J_m3 is not None:
            if enthalpy is not None:
                raise TypeError("both enthalpy and enthalpy_J_m3 were supplied")
            enthalpy = enthalpy_J_m3
        if conductivity is None or capacity is None:
            raise TypeError("conductivity and capacity arrays are required")

        knots = np.array(temperature_C, dtype=float, copy=True)
        conductivity_values = np.array(conductivity, dtype=float, copy=True)
        capacity_values = np.array(capacity, dtype=float, copy=True)
        if (knots.ndim != 1 or knots.size < 2 or conductivity_values.shape != knots.shape
                or capacity_values.shape != knots.shape):
            raise ValueError("material table needs at least two knots and matching k, c arrays")
        if not _finite(knots, conductivity_values, capacity_values):
            raise ValueError("material table values must be finite")
        if np.any(np.diff(knots) <= 0.0) or knots[0] < ABSOLUTE_ZERO_C:
            raise ValueError(
                "material table temperatures must increase and stay above absolute zero")
        if np.any(conductivity_values <= 0.0) or np.any(capacity_values <= 0.0):
            raise ValueError("material table conductivity and capacity must be positive")
        if enthalpy is None:
            increments = 0.5 * (capacity_values[:-1] + capacity_values[1:]) * np.diff(knots)
            enthalpy_values = np.concatenate(([0.0], np.cumsum(increments)))
        else:
            enthalpy_values = np.array(enthalpy, dtype=float, copy=True)
        if (enthalpy_values.shape != knots.shape or not _finite(enthalpy_values)
                or np.any(np.diff(enthalpy_values) <= 0.0)):
            raise ValueError("material table enthalpy must be finite and strictly increasing")

        self.temperature_C = knots
        self.conductivity_W_mK = conductivity_values
        self.volumetric_heat_capacity_J_m3K = capacity_values
        self.enthalpy_J_m3 = enthalpy_values
        self._kernel: Float64ThermalPropertyKernel | None = None

    @classmethod
    def from_thermal_property_table(cls, table: ThermalPropertyTable) -> MaterialTable:
        """Build a solver adapter from an admitted immutable property-table snapshot."""
        kernel = Float64ThermalPropertyKernel(table)
        lower, upper = kernel.temperature_range_C
        if table.storage_authority == "PRIMITIVE_PROPERTIES":
            native_knots = set(kernel._union_knots)
        else:
            native_knots = set(kernel._direct_enthalpy.temperature_C)
        native_knots.update(kernel._conductivity.temperature_C)
        knots = np.asarray(sorted({lower, upper, *(value for value in native_knots
                                                  if lower < value < upper)}), dtype=float)
        conductivity_values = []
        capacity_values = []
        enthalpy_values = []
        for temperature_C in knots:
            temperature = float(temperature_C)
            point = kernel.evaluate(temperature, side=kernel.solver_side(temperature))
            conductivity_values.append(point.conductivity_W_mK)
            capacity_values.append(point.volumetric_heat_capacity_J_m3K)
            enthalpy_values.append(point.enthalpy_J_m3)
        instance = cls(knots, conductivity_values, capacity_values, enthalpy_values)
        instance._kernel = kernel
        return instance

    @property
    def conductivity(self):
        return self.conductivity_W_mK

    @property
    def capacity(self):
        return self.volumetric_heat_capacity_J_m3K

    @property
    def enthalpy(self):
        return self.enthalpy_J_m3

    @property
    def kernel(self) -> Float64ThermalPropertyKernel | None:
        return self._kernel

    def at(self, temperature_C=None, **legacy):
        """Return ``(k, Cv, H, dk/dT, dH/dT)`` for scalar or array temperatures.

        The legacy keyword ``T`` remains accepted.
        """
        if "T" in legacy:
            if temperature_C is not None:
                raise TypeError("both temperature_C and T were supplied")
            temperature_C = legacy.pop("T")
        if legacy:
            raise TypeError(f"unexpected MaterialTable.at keyword(s): {', '.join(sorted(legacy))}")
        if temperature_C is None:
            raise TypeError("at requires temperature_C")
        values = np.asarray(temperature_C, dtype=float)
        if self._kernel is None:
            knots = self.temperature_C
            if np.any(values < knots[0]) or np.any(values > knots[-1]):
                raise ValueError("material temperature outside table range")
            segment = np.clip(np.searchsorted(knots, values, side="right") - 1, 0, knots.size - 2)
            width = knots[segment + 1] - knots[segment]
            conductivity_slope = (
                self.conductivity_W_mK[segment + 1] - self.conductivity_W_mK[segment]
            ) / width
            enthalpy_slope = (
                self.enthalpy_J_m3[segment + 1] - self.enthalpy_J_m3[segment]
            ) / width
            return (
                np.interp(values, knots, self.conductivity_W_mK),
                np.interp(values, knots, self.volumetric_heat_capacity_J_m3K),
                np.interp(values, knots, self.enthalpy_J_m3),
                conductivity_slope,
                enthalpy_slope,
            )

        output = [np.empty(values.shape, dtype=np.float64) for _ in range(5)]
        for index, temperature in enumerate(values.flat):
            point = self._kernel.evaluate(
                float(temperature), side=self._kernel.solver_side(float(temperature)))
            output[0].flat[index] = point.conductivity_W_mK
            output[1].flat[index] = point.volumetric_heat_capacity_J_m3K
            output[2].flat[index] = point.enthalpy_J_m3
            output[3].flat[index] = point.conductivity_slope_W_mK2
            output[4].flat[index] = point.volumetric_heat_capacity_J_m3K
        return tuple(output)

    def trial_enthalpy_change(self, accepted_temperature_C, trial_temperature_C):
        """Return local trial increments; never subtract two reference-prefix enthalpies."""
        if self._kernel is None:
            delta = np.subtract(trial_temperature_C, accepted_temperature_C, dtype=float)
            return self.trial_secant_capacity(accepted_temperature_C, trial_temperature_C) * delta
        accepted = np.asarray(accepted_temperature_C, dtype=float)
        trial = np.asarray(trial_temperature_C, dtype=float)
        if accepted.shape != trial.shape:
            raise ValueError("accepted and trial temperature shapes must match")
        output = np.empty(accepted.shape, dtype=np.float64)
        for index, (old, new) in enumerate(zip(accepted.flat, trial.flat, strict=True)):
            output.flat[index] = self._kernel.trial_enthalpy_change(float(old), float(new))
        return output

    def trial_secant_capacity(self, accepted_temperature_C, trial_temperature_C):
        """Return the consistent secant capacity for trial states, including exact zero branch."""
        if self._kernel is None:
            # For linear H between knots, integrate its segment slopes over
            # the temperature interval. This cancels any common enthalpy datum
            # before multiplying by delta T. At zero use at(T)'s one-sided slope.
            a, b = np.broadcast_arrays(
                np.asarray(accepted_temperature_C, dtype=float),
                np.asarray(trial_temperature_C, dtype=float),
            )
            knots = self.temperature_C
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError("nonfinite temperature")
            if np.any((np.minimum(a, b) < knots[0]) | (np.maximum(a, b) > knots[-1])):
                raise ValueError("material temperature outside table range")
            slopes = np.diff(self.enthalpy_J_m3) / np.diff(knots)
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            first = np.minimum(np.searchsorted(knots, lo, side="right") - 1, slopes.size - 1)
            last = np.searchsorted(knots, hi, side="left") - 1
            result = np.array(slopes[first], copy=True)
            for i in np.flatnonzero(first < last):
                start, stop = first.flat[i], last.flat[i]
                widths = np.diff(np.r_[lo.flat[i], knots[start + 1:stop + 1], hi.flat[i]])
                result.flat[i] = widths @ slopes[start:stop + 1] / (hi.flat[i] - lo.flat[i])
            return result
        accepted = np.asarray(accepted_temperature_C, dtype=float)
        trial = np.asarray(trial_temperature_C, dtype=float)
        if accepted.shape != trial.shape:
            raise ValueError("accepted and trial temperature shapes must match")
        output = np.empty(accepted.shape, dtype=np.float64)
        for index, (old, new) in enumerate(zip(accepted.flat, trial.flat, strict=True)):
            # A directional side is required only for the zero-increment differential
            # branch. For a nonzero secant, the secant itself is side-independent; the
            # solver's one-sided knot convention is applied separately by ``at()`` to
            # the endpoint differential capacity used in the consistent Jacobian.
            side = self._kernel.solver_side(float(new)) if old == new else None
            output.flat[index] = self._kernel.trial_secant_capacity(
                float(old), float(new), side=side)
        return output

    def check_accepted_transition(self, previous_temperature_C, new_temperature_C):
        if self._kernel is None:
            return
        previous = np.asarray(previous_temperature_C, dtype=float)
        new = np.asarray(new_temperature_C, dtype=float)
        if previous.shape != new.shape:
            raise ValueError("accepted temperature shapes must match")
        for old, current in zip(previous.flat, new.flat, strict=True):
            self._kernel.check_accepted_transition(float(old), float(current))
