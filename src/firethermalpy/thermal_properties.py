"""TH#8 fictional property tables only. No solver, material law or admission."""
from __future__ import annotations

import bisect
import math
import struct
from dataclasses import dataclass
from fractions import Fraction

from .material_registry import (
    ContractError,
    NumericArray,
    ResolvedMaterial,
    compute_material_digest,
    real,
    require,
)

TABLE_SCHEMA = "thermal-property-table/0.1"


def _values(array: NumericArray) -> tuple[float, ...]:
    require(type(array) is NumericArray, "exact NumericArray required")
    require(array.dtype == "<f8" and len(array.shape) == 1 and array.shape[0] >= 2,
            "one-dimensional binary64 table with at least two knots required")
    return tuple(value for (value,) in struct.iter_unpack("<d", array.payload))


def _finite(value: Fraction, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except OverflowError as error:
        raise ContractError("property arithmetic exceeds binary64 range") from error
    require(math.isfinite(result) and (value == 0 or result != 0.0)
            and (not positive or result > 0.0),
            "property arithmetic is nonfinite or not representably positive")
    return result


@dataclass(frozen=True, slots=True)
class PropertyCurve:
    """Native local-free temperature axis and SI quantity values.

    Both arrays have shape (n_temperature,), float64, no spatial coordinates.
    Index is the original ascending temperature row, not a material ID.
    quantity identifies the SI unit via the exact field name.
    """

    quantity: str
    temperature_C: NumericArray
    values: NumericArray

    def __post_init__(self) -> None:
        require(type(self.quantity) is str and self.quantity in (
            "conductivity_W_mK", "density_kg_m3", "specific_heat_J_kgK", "enthalpy_J_m3"
        ), "unknown quantity or SI unit")
        temperatures = _values(self.temperature_C)
        values = _values(self.values)
        require(len(temperatures) == len(values), "temperature/value shape mismatch")
        require(temperatures[0] >= -273.15 and all(
            left < right for left, right in zip(temperatures[:-1], temperatures[1:], strict=True)
        ), "temperature knots must strictly ascend above absolute zero")
        if self.quantity == "enthalpy_J_m3":
            require(all(left < right for left, right in zip(values[:-1], values[1:], strict=True)),
                    "direct enthalpy must strictly increase")
            for index in range(len(values) - 1):
                _finite(self._slope(index), positive=True)
        else:
            require(all(value > 0.0 for value in values), "primitive values must be positive")

    def knots(self) -> tuple[float, ...]:
        return _values(self.temperature_C)

    def _slope(self, index: int) -> Fraction:
        knots = self.knots()
        values = _values(self.values)
        return (Fraction(values[index + 1]) - Fraction(values[index])) / (
            Fraction(knots[index + 1]) - Fraction(knots[index]))

    def _at(self, temperature_C: float) -> Fraction:
        knots = self.knots()
        values = _values(self.values)
        require(knots[0] <= temperature_C <= knots[-1], "curve extrapolation rejected")
        index = bisect.bisect_left(knots, temperature_C)
        if knots[index] == temperature_C:
            return Fraction(values[index])
        return Fraction(values[index - 1]) + self._slope(index - 1) * (
            Fraction(temperature_C) - Fraction(knots[index - 1]))

    def record(self) -> dict:
        return {"quantity": self.quantity, "temperature_C": self.temperature_C,
                "values": self.values}


@dataclass(frozen=True, slots=True)
class ThermalPropertyPoint:
    temperature_C: float
    conductivity_W_mK: float
    density_kg_m3: float | None
    specific_heat_J_kgK: float | None
    volumetric_heat_capacity_J_m3K: float
    enthalpy_J_m3: float


@dataclass(frozen=True, slots=True)
class ThermalPropertyTable:
    """Fictional D2-B storage/conduction contract in reference-volume SI units.

    Native curve axes are independent. The resolved request is the evaluation
    domain and must be fully covered by every authoritative curve.
    Exact binary64 inputs are treated as rational numbers for analytic interval
    integration, then rounded once per reported quantity. This is not a fast
    solver kernel. No actual material provenance or history admission is implied.
    """

    resolved: ResolvedMaterial
    reference_temperature_C: float
    storage_authority: str
    density_basis: str
    interpolation_policy: str
    extrapolation_policy: str
    history_policy: str
    conductivity: PropertyCurve
    density: PropertyCurve | None = None
    specific_heat: PropertyCurve | None = None
    direct_enthalpy: PropertyCurve | None = None

    def __post_init__(self) -> None:
        require(type(self.resolved) is ResolvedMaterial, "exact resolved metadata required")
        require(self.resolved.scope == "SYNTHETIC_V1" and self.resolved.preset.source.is_fictional,
                "only fictional synthetic metadata is permitted")
        real(self.reference_temperature_C)
        require(type(self.density_basis) is str and self.density_basis == "REFERENCE_VOLUME",
                "reference-volume storage basis required")
        require(type(self.interpolation_policy) is str and
                self.interpolation_policy == "CONTINUOUS_PIECEWISE_LINEAR",
                "only continuous piecewise-linear native curves are supported")
        require(type(self.extrapolation_policy) is str and self.extrapolation_policy == "REJECT",
                "extrapolation must be rejected")
        require(type(self.history_policy) is str and self.history_policy in
                ("REVERSIBLE", "HEATING_ONLY"), "history-dependent storage unsupported")
        require(type(self.storage_authority) is str and self.storage_authority in
                ("PRIMITIVE_PROPERTIES", "VOLUMETRIC_ENTHALPY"), "unknown storage authority")
        self._check_curve(self.conductivity, "conductivity_W_mK")
        if self.storage_authority == "PRIMITIVE_PROPERTIES":
            require(self.direct_enthalpy is None, "mixed storage authority rejected")
            self._check_curve(self.density, "density_kg_m3")
            self._check_curve(self.specific_heat, "specific_heat_J_kgK")
        else:
            require(self.density is None and self.specific_heat is None,
                    "mixed storage authority rejected")
            self._check_curve(self.direct_enthalpy, "enthalpy_J_m3")
        self._check_temperature(self.reference_temperature_C)
        # Validate representative endpoint storage arithmetic before publication.
        for temperature_C in self.temperature_range_C:
            self._capacity(temperature_C, None)
            self.enthalpy(temperature_C)

    @property
    def temperature_range_C(self) -> tuple[float, float]:
        return self.resolved.temperature_range_C

    def _check_curve(self, curve: PropertyCurve | None, quantity: str) -> None:
        require(type(curve) is PropertyCurve and curve.quantity == quantity,
                f"exact {quantity} curve required")
        knots = curve.knots()
        lower, upper = self.temperature_range_C
        require(knots[0] <= lower and upper <= knots[-1],
                f"{quantity} does not cover resolved temperature domain")

    def _check_temperature(self, temperature_C: float) -> None:
        real(temperature_C)
        lower, upper = self.temperature_range_C
        require(lower <= temperature_C <= upper, "temperature outside resolved domain")

    def _check_side(self, temperature_C: float, side: str | None) -> None:
        require(side is None or (type(side) is str and side in ("left", "right")),
                "derivative side must be left, right or None")
        lower, upper = self.temperature_range_C
        require(not (temperature_C == lower and side == "left") and
                not (temperature_C == upper and side == "right"),
                "outward endpoint derivative rejected")

    def _capacity(self, temperature_C: float, side: str | None) -> float:
        self._check_temperature(temperature_C)
        self._check_side(temperature_C, side)
        if self.storage_authority == "PRIMITIVE_PROPERTIES":
            return _finite(self.density._at(temperature_C) * self.specific_heat._at(temperature_C),
                           positive=True)
        knots = self.direct_enthalpy.knots()
        index = bisect.bisect_left(knots, temperature_C)
        if knots[index] == temperature_C:
            lower, upper = self.temperature_range_C
            if temperature_C == upper:
                index -= 1
            elif temperature_C != lower:
                require(side is not None, "direct enthalpy interior knot requires derivative side")
                index -= int(side == "left")
        else:
            index -= 1
        return _finite(self.direct_enthalpy._slope(index), positive=True)

    def _integral(self, start_temperature_C: float, end_temperature_C: float) -> Fraction:
        if start_temperature_C == end_temperature_C:
            return Fraction(0)
        if start_temperature_C > end_temperature_C:
            return -self._integral(end_temperature_C, start_temperature_C)
        if self.storage_authority == "VOLUMETRIC_ENTHALPY":
            return (self.direct_enthalpy._at(end_temperature_C)
                    - self.direct_enthalpy._at(start_temperature_C))
        knots = sorted({
            start_temperature_C, end_temperature_C,
            *(temperature_C for curve in (self.density, self.specific_heat)
              for temperature_C in curve.knots()
              if start_temperature_C < temperature_C < end_temperature_C),
        })
        total = Fraction(0)
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            density_left, density_right = self.density._at(left), self.density._at(right)
            heat_left, heat_right = self.specific_heat._at(left), self.specific_heat._at(right)
            # Exact integral of the product of two linear functions on this interval.
            total += (Fraction(right) - Fraction(left)) * (
                2 * density_left * heat_left + density_left * heat_right
                + density_right * heat_left + 2 * density_right * heat_right) / 6
        return total

    def enthalpy(self, temperature_C: float) -> float:
        """Return reference-normalized H in J/m3. Negative H below reference is valid."""
        self._check_temperature(temperature_C)
        return _finite(self._integral(self.reference_temperature_C, temperature_C))

    def evaluate(self, temperature_C: float, *, side: str | None = None) -> ThermalPropertyPoint:
        """Stateless point evaluation. Direct H interior knots require explicit derivative side."""
        capacity = self._capacity(temperature_C, side)
        return ThermalPropertyPoint(
            temperature_C, _finite(self.conductivity._at(temperature_C), positive=True),
            None if self.density is None else _finite(
                self.density._at(temperature_C), positive=True),
            None if self.specific_heat is None else _finite(
                self.specific_heat._at(temperature_C), positive=True),
            capacity, self.enthalpy(temperature_C))

    def _check_path(self, start_temperature_C: float, end_temperature_C: float) -> None:
        self._check_temperature(start_temperature_C)
        self._check_temperature(end_temperature_C)
        require(self.history_policy == "REVERSIBLE" or end_temperature_C >= start_temperature_C,
                "heating-only accepted temperature change cannot cool")

    def enthalpy_change(self, start_temperature_C: float, end_temperature_C: float) -> float:
        """Return signed storage change for a declared accepted temperature pair, J/m3."""
        self._check_path(start_temperature_C, end_temperature_C)
        return _finite(self._integral(start_temperature_C, end_temperature_C))

    def secant_capacity(self, start_temperature_C: float, end_temperature_C: float, *,
                        side: str | None = None) -> float:
        """J/(m3 K); exact change divided by temperature change, or differential at zero."""
        self._check_path(start_temperature_C, end_temperature_C)
        if start_temperature_C == end_temperature_C:
            return self._capacity(end_temperature_C, side)
        require(side is None, "derivative side applies only to zero-increment secant")
        return _finite(
            self._integral(start_temperature_C, end_temperature_C) /
            (Fraction(end_temperature_C) - Fraction(start_temperature_C)), positive=True)

    @property
    def thermal_property_table_sha256(self) -> str:
        """Actual normalized property payload identity, separate from resolved metadata SHA."""
        return compute_material_digest({
            "schema_version": TABLE_SCHEMA,
            "preset_id": self.resolved.preset.preset_id,
            "preset_version": self.resolved.preset.preset_version,
            "resolved_material_sha256": self.resolved.resolved_material_sha256,
            "temperature_range_C": self.temperature_range_C,
            "reference_temperature_C": self.reference_temperature_C,
            "storage_authority": self.storage_authority, "density_basis": self.density_basis,
            "interpolation_policy": self.interpolation_policy,
            "extrapolation_policy": self.extrapolation_policy,
            "history_policy": self.history_policy,
            "curves": [curve.record() for curve in
                       (self.conductivity, self.density, self.specific_heat, self.direct_enthalpy)
                       if curve is not None],
        })
