"""Binary64 production evaluation for immutable synthetic thermal-property tables.

The exact Fraction implementation in :mod:`firethermalpy.thermal_properties` remains the
reference oracle. Exact arithmetic is used only during construction-time admission; point and
increment queries use Python IEEE-754 binary64 arithmetic.
"""
from __future__ import annotations

import bisect
import math
import struct
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

from .material_registry import ContractError, compute_material_digest
from .thermal_properties import PropertyCurve, ThermalPropertyTable

KERNEL_SCHEMA: Final = "float64-thermal-property-kernel/1"
KERNEL_VERSION: Final = 1
MIN_NORMAL: Final = sys.float_info.min
MAX_FINITE: Final = sys.float_info.max
MIN_SUBNORMAL: Final = math.ulp(0.0)
_MIN_NORMAL_EXACT: Final = Fraction.from_float(MIN_NORMAL)
_MAX_FINITE_EXACT: Final = Fraction.from_float(MAX_FINITE)


@dataclass(frozen=True, slots=True)
class Float64ThermalPropertyPoint:
    """One evaluated thermal-property point in SI units."""

    temperature_C: float
    conductivity_W_mK: float
    density_kg_m3: float | None
    specific_heat_J_kgK: float | None
    volumetric_heat_capacity_J_m3K: float
    enthalpy_J_m3: float
    conductivity_slope_W_mK2: float


@dataclass(frozen=True, slots=True)
class _FloatCurve:
    quantity: str
    temperature_C: tuple[float, ...]
    values: tuple[float, ...]
    slopes: tuple[float, ...]

    @classmethod
    def from_curve(cls, curve: PropertyCurve, *, with_slopes: bool = True,
                   domain: tuple[float, float] | None = None) -> _FloatCurve:
        knots = tuple(_unpack_f64(curve.temperature_C.payload))
        values = tuple(_unpack_f64(curve.values.payload))
        slopes = []
        for index in range(len(knots) - 1):
            if not with_slopes:
                slopes.append(0.0)
                continue
            if domain is not None and (
                    knots[index + 1] <= domain[0] or knots[index] >= domain[1]):
                slopes.append(0.0)
                continue
            exact_slope = (
                (Fraction.from_float(values[index + 1]) - Fraction.from_float(values[index])) /
                (Fraction.from_float(knots[index + 1]) - Fraction.from_float(knots[index]))
            )
            slopes.append(_fraction_to_float(exact_slope, f"{curve.quantity} segment slope"))
        return cls(curve.quantity, knots, values, tuple(slopes))

    def at(self, temperature_C: float) -> float:
        knots = self.temperature_C
        index = bisect.bisect_right(knots, temperature_C) - 1
        if index < 0 or index >= len(knots) - 1:
            if temperature_C == knots[-1]:
                return self.values[-1]
            if temperature_C == knots[0]:
                return self.values[0]
            raise ContractError(f"{self.quantity} extrapolation rejected")
        left_temperature = knots[index]
        right_temperature = knots[index + 1]
        left_value = self.values[index]
        right_value = self.values[index + 1]
        if temperature_C == left_temperature:
            return left_value
        if temperature_C == right_temperature:
            return right_value
        fraction = (temperature_C - left_temperature) / (right_temperature - left_temperature)
        try:
            result = math.fsum((left_value * (1.0 - fraction), right_value * fraction))
        except OverflowError as error:
            raise ContractError(f"{self.quantity} interpolation overflow") from error
        if not math.isfinite(result):
            raise ContractError(f"{self.quantity} interpolation is nonfinite")
        return result

    def segment_index(self, temperature_C: float, side: str | None,
                      domain: tuple[float, float], *, require_side: bool = False) -> int:
        knots = self.temperature_C
        index = bisect.bisect_left(knots, temperature_C)
        is_knot = index < len(knots) and knots[index] == temperature_C
        if not is_knot:
            return bisect.bisect_right(knots, temperature_C) - 1
        if temperature_C == domain[0]:
            return index
        if temperature_C == domain[1]:
            return index - 1
        if index == 0:
            return 0
        if index == len(knots) - 1:
            return index - 1
        if require_side and side is None:
            raise ContractError(f"{self.quantity} internal knot requires side='left' or 'right'")
        return index - 1 if side == "left" else index


def _unpack_f64(payload: bytes) -> tuple[float, ...]:
    return tuple(value for (value,) in struct.iter_unpack("<d", payload))


def _strict_float(value: object, name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ContractError(f"{name} must be a finite Python binary64 float")
    return value


def _fraction_to_float(value: Fraction, name: str) -> float:
    try:
        result = float(value)
    except OverflowError as error:
        raise ContractError(f"{name} exceeds binary64 range") from error
    if not math.isfinite(result):
        raise ContractError(f"{name} is nonfinite")
    return result


def _require_exact_normal(value: Fraction, name: str, *, positive: bool = False) -> None:
    if positive and value <= 0:
        raise ContractError(f"{name} must be positive")
    magnitude = abs(value)
    if magnitude < _MIN_NORMAL_EXACT or magnitude > _MAX_FINITE_EXACT:
        raise ContractError(f"{name} is outside the exact binary64 normal range")


def _require_normal_result(value: float, name: str, *, allow_zero: bool = False,
                           positive: bool = False) -> float:
    if not math.isfinite(value):
        raise ContractError(f"{name} is nonfinite")
    if value == 0.0:
        if allow_zero:
            return 0.0
        raise ContractError(f"{name} rounded a nonzero result to zero")
    if abs(value) < MIN_NORMAL:
        raise ContractError(f"{name} is subnormal")
    if positive and value <= 0.0:
        raise ContractError(f"{name} must be positive")
    return value


def _scaled_product(left: float, right: float, factor: float = 1.0) -> float:
    """Multiply finite factors after exponent scaling to avoid avoidable intermediates."""
    left_mantissa, left_exponent = math.frexp(left)
    right_mantissa, right_exponent = math.frexp(right)
    factor_mantissa, factor_exponent = math.frexp(factor)
    mantissa = (left_mantissa * right_mantissa) * factor_mantissa
    exponent = left_exponent + right_exponent + factor_exponent
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.inf


def _exact_curve_values(curve: PropertyCurve) -> tuple[tuple[Fraction, ...],
                                                       tuple[Fraction, ...]]:
    knots = tuple(Fraction.from_float(value) for value in _unpack_f64(curve.temperature_C.payload))
    values = tuple(Fraction.from_float(value) for value in _unpack_f64(curve.values.payload))
    return knots, values


def _exact_curve_at(curve: PropertyCurve, temperature_C: Fraction) -> Fraction:
    knots, values = _exact_curve_values(curve)
    index = bisect.bisect_left(knots, temperature_C)
    if index < len(knots) and knots[index] == temperature_C:
        return values[index]
    if index == 0 or index == len(knots):
        raise ContractError(f"{curve.quantity} does not cover resolved domain")
    left = index - 1
    slope = (values[index] - values[left]) / (knots[index] - knots[left])
    return values[left] + slope * (temperature_C - knots[left])


def _clipped_union_knots(table: ThermalPropertyTable) -> tuple[Fraction, ...]:
    lower, upper = (Fraction.from_float(value) for value in table.temperature_range_C)
    values = {lower, upper}
    for curve in (table.density, table.specific_heat):
        knots, _ = _exact_curve_values(curve)
        values.update(value for value in knots if lower < value < upper)
    return tuple(sorted(values))


def _exact_primitive_integral(table: ThermalPropertyTable, start: float,
                              end: float) -> Fraction:
    if start == end:
        return Fraction(0)
    if start > end:
        return -_exact_primitive_integral(table, end, start)
    start_exact = Fraction.from_float(start)
    end_exact = Fraction.from_float(end)
    knots = {start_exact, end_exact}
    for curve in (table.density, table.specific_heat):
        native, _ = _exact_curve_values(curve)
        knots.update(value for value in native if start_exact < value < end_exact)
    ordered = sorted(knots)
    total = Fraction(0)
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        density_left = _exact_curve_at(table.density, left)
        density_right = _exact_curve_at(table.density, right)
        heat_left = _exact_curve_at(table.specific_heat, left)
        heat_right = _exact_curve_at(table.specific_heat, right)
        total += (right - left) * (
            2 * density_left * heat_left + density_left * heat_right
            + density_right * heat_left + 2 * density_right * heat_right) / 6
    return total


def _exact_direct_integral(curve: PropertyCurve, start: float, end: float) -> Fraction:
    if start == end:
        return Fraction(0)
    if start > end:
        return -_exact_direct_integral(curve, end, start)
    start_exact = Fraction.from_float(start)
    end_exact = Fraction.from_float(end)
    knots, values = _exact_curve_values(curve)
    points = sorted({start_exact, end_exact,
                     *(value for value in knots if start_exact < value < end_exact)})
    total = Fraction(0)
    for left, right in zip(points[:-1], points[1:], strict=True):
        midpoint = (left + right) / 2
        index = bisect.bisect_right(knots, midpoint) - 1
        slope = (values[index + 1] - values[index]) / (knots[index + 1] - knots[index])
        total += slope * (right - left)
    return total


class Float64ThermalPropertyKernel:
    """Admitted float64 evaluator for one immutable ``ThermalPropertyTable`` snapshot."""

    __slots__ = (
        "_table", "_domain", "_conductivity", "_density", "_specific_heat",
        "_direct_enthalpy", "_union_knots", "_kernel_sha256", "_table_sha256",
        "_resolved_sha256", "_capacity_bounds_exact",
    )

    def __init__(self, table: ThermalPropertyTable) -> None:
        if type(table) is not ThermalPropertyTable:
            raise ContractError("exact immutable ThermalPropertyTable required")
        self._table = table
        self._domain = table.temperature_range_C
        self._conductivity = _FloatCurve.from_curve(table.conductivity, domain=self._domain)
        self._density = (
            None if table.density is None else _FloatCurve.from_curve(
                table.density, with_slopes=False, domain=self._domain))
        self._specific_heat = (
            None if table.specific_heat is None else _FloatCurve.from_curve(
                table.specific_heat, with_slopes=False, domain=self._domain))
        self._direct_enthalpy = (
            None if table.direct_enthalpy is None else _FloatCurve.from_curve(
                table.direct_enthalpy, domain=self._domain))
        self._union_knots = (() if self._density is None else tuple(
            float(value) for value in _clipped_union_knots(table)))
        self._capacity_bounds_exact = self._audit_admission(table)
        self._table_sha256 = table.thermal_property_table_sha256
        self._resolved_sha256 = table.resolved.resolved_material_sha256
        self._kernel_sha256 = compute_material_digest({
            "schema": KERNEL_SCHEMA,
            "version": KERNEL_VERSION,
            "table_sha256": self._table_sha256,
            "resolved_material_sha256": self._resolved_sha256,
            "admission": "EXACT_BINARY64_NORMAL_ONLY",
            "arithmetic": "IEEE754_BINARY64_NO_FASTMATH",
            "primitive_integral": "QUADRATIC_PRODUCT_UNION_KNOTS",
            "direct_enthalpy_increment": "LOCAL_SEGMENT_SLOPE",
            "trial_state": "STATELESS_CALLER_COMMIT",
        })

    @property
    def table(self) -> ThermalPropertyTable:
        return self._table

    @property
    def temperature_range_C(self) -> tuple[float, float]:
        return self._domain

    @property
    def storage_authority(self) -> str:
        return self._table.storage_authority

    @property
    def history_policy(self) -> str:
        return self._table.history_policy

    @property
    def thermal_property_table_sha256(self) -> str:
        return self._table_sha256

    @property
    def resolved_material_sha256(self) -> str:
        return self._resolved_sha256

    @property
    def kernel_sha256(self) -> str:
        return self._kernel_sha256

    @property
    def capacity_bounds_exact(self) -> tuple[Fraction, Fraction]:
        """Exact construction-audit extrema; not used by hot query methods."""
        return self._capacity_bounds_exact

    def _audit_admission(self, table: ThermalPropertyTable) -> tuple[Fraction, Fraction]:
        lower, upper = (Fraction.from_float(value) for value in self._domain)
        conductivity_knots, conductivity_values = _exact_curve_values(table.conductivity)
        conductivity_candidates = [
            _exact_curve_at(table.conductivity, lower),
            _exact_curve_at(table.conductivity, upper),
            *(value for knot, value in zip(conductivity_knots, conductivity_values, strict=True)
              if lower < knot < upper),
        ]
        for value in conductivity_candidates:
            _require_exact_normal(value, "conductivity_W_mK", positive=True)

        if table.storage_authority == "PRIMITIVE_PROPERTIES":
            density_knots, density_values = _exact_curve_values(table.density)
            heat_knots, heat_values = _exact_curve_values(table.specific_heat)
            for label, knots, values in (
                ("density_kg_m3", density_knots, density_values),
                ("specific_heat_J_kgK", heat_knots, heat_values),
            ):
                candidates = [
                    _exact_curve_at(table.density if label == "density_kg_m3"
                                    else table.specific_heat, lower),
                    _exact_curve_at(table.density if label == "density_kg_m3"
                                    else table.specific_heat, upper),
                    *(value for knot, value in zip(knots, values, strict=True)
                      if lower < knot < upper),
                ]
                for value in candidates:
                    _require_exact_normal(value, label, positive=True)

            capacity_candidates: list[Fraction] = []
            union_knots = _clipped_union_knots(table)
            for left, right in zip(union_knots[:-1], union_knots[1:], strict=True):
                rho_left = _exact_curve_at(table.density, left)
                rho_right = _exact_curve_at(table.density, right)
                cp_left = _exact_curve_at(table.specific_heat, left)
                cp_right = _exact_curve_at(table.specific_heat, right)
                delta_rho = rho_right - rho_left
                delta_cp = cp_right - cp_left
                coefficient_a = rho_left * cp_left
                coefficient_b = rho_left * delta_cp + cp_left * delta_rho
                coefficient_c = delta_rho * delta_cp
                capacity_candidates.extend((coefficient_a, coefficient_a + coefficient_b
                                            + coefficient_c))
                if coefficient_c:
                    stationary = -coefficient_b / (2 * coefficient_c)
                    if 0 < stationary < 1:
                        capacity_candidates.append(
                            coefficient_a + coefficient_b * stationary
                            + coefficient_c * stationary * stationary)
            if not capacity_candidates:
                raise ContractError("primitive capacity audit has no intervals")
            for value in capacity_candidates:
                _require_exact_normal(value, "volumetric_heat_capacity_J_m3K", positive=True)
            capacity_min = min(capacity_candidates)
            capacity_max = max(capacity_candidates)
            for temperature_C in self._domain:
                value = _exact_primitive_integral(
                    table, table.reference_temperature_C, temperature_C)
                if temperature_C != table.reference_temperature_C:
                    _require_exact_normal(value, "enthalpy_J_m3")
            return capacity_min, capacity_max

        curve = table.direct_enthalpy
        direct_knots, direct_values = _exact_curve_values(curve)
        slope_candidates: list[Fraction] = []
        for index in range(len(direct_knots) - 1):
            if direct_knots[index + 1] <= lower or direct_knots[index] >= upper:
                continue
            slope = ((direct_values[index + 1] - direct_values[index]) /
                     (direct_knots[index + 1] - direct_knots[index]))
            _require_exact_normal(slope, "direct enthalpy segment slope", positive=True)
            slope_candidates.append(slope)
        if not slope_candidates:
            raise ContractError("direct enthalpy has no segment in resolved domain")
        for temperature_C in self._domain:
            value = _exact_direct_integral(
                curve, table.reference_temperature_C, temperature_C)
            if temperature_C != table.reference_temperature_C:
                _require_exact_normal(value, "enthalpy_J_m3")
        return min(slope_candidates), max(slope_candidates)

    def solver_side(self, temperature_C: float) -> str | None:
        """Deterministic TRI3 convention: right derivative at internal direct-H knots.

        The lower and upper resolved endpoints use their sole inward derivative.
        """
        temperature = self._check_temperature(temperature_C)
        if self._direct_enthalpy is None:
            return None
        index = bisect.bisect_left(self._direct_enthalpy.temperature_C, temperature)
        if (self._domain[0] < temperature < self._domain[1]
                and index < len(self._direct_enthalpy.temperature_C)
                and self._direct_enthalpy.temperature_C[index] == temperature
                and 0 < index < len(self._direct_enthalpy.temperature_C) - 1):
            return "right"
        return None

    def _check_temperature(self, temperature_C: object, name: str = "temperature_C") -> float:
        value = _strict_float(temperature_C, name)
        if not self._domain[0] <= value <= self._domain[1]:
            raise ContractError(f"{name} outside resolved temperature domain")
        return value

    @staticmethod
    def _check_side(side: str | None, temperature_C: float,
                    domain: tuple[float, float]) -> None:
        if side is not None and (type(side) is not str or side not in ("left", "right")):
            raise ContractError("side must be None, 'left' or 'right'")
        if temperature_C == domain[0] and side == "left":
            raise ContractError("outward derivative at lower domain endpoint")
        if temperature_C == domain[1] and side == "right":
            raise ContractError("outward derivative at upper domain endpoint")

    def _capacity(self, temperature_C: float, side: str | None) -> float:
        if self._density is not None:
            density = self._density.at(temperature_C)
            specific_heat = self._specific_heat.at(temperature_C)
            result = density * specific_heat
            return _require_normal_result(result, "volumetric_heat_capacity_J_m3K")
        curve = self._direct_enthalpy
        index = curve.segment_index(temperature_C, side, self._domain, require_side=True)
        return _require_normal_result(curve.slopes[index], "differential_capacity_J_m3K")

    def _conductivity_slope(self, temperature_C: float, side: str | None) -> float:
        index = self._conductivity.segment_index(temperature_C, side, self._domain)
        return self._conductivity.slopes[index]

    def _primitive_increment_positive(self, start_temperature_C: float,
                                      end_temperature_C: float) -> float:
        knots = [start_temperature_C, end_temperature_C]
        knots.extend(value for value in self._union_knots
                     if start_temperature_C < value < end_temperature_C)
        knots = sorted(set(knots))
        increments = []
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            density_left = self._density.at(left)
            density_right = self._density.at(right)
            heat_left = self._specific_heat.at(left)
            heat_right = self._specific_heat.at(right)
            try:
                mean_capacity = math.fsum((
                    _scaled_product(density_left, heat_left, 1.0 / 3.0),
                    _scaled_product(density_left, heat_right, 1.0 / 6.0),
                    _scaled_product(density_right, heat_left, 1.0 / 6.0),
                    _scaled_product(density_right, heat_right, 1.0 / 3.0),
                ))
            except OverflowError as error:
                raise ContractError("mean volumetric capacity exceeds binary64 range") from error
            delta_temperature = right - left
            increments.append(_scaled_product(delta_temperature, mean_capacity))
        try:
            return math.fsum(increments)
        except OverflowError as error:
            raise ContractError("enthalpy increment exceeds binary64 range") from error

    def _direct_increment_positive(self, start_temperature_C: float,
                                   end_temperature_C: float) -> float:
        curve = self._direct_enthalpy
        knots = [start_temperature_C, end_temperature_C]
        knots.extend(value for value in curve.temperature_C
                     if start_temperature_C < value < end_temperature_C)
        knots = sorted(set(knots))
        increments = []
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            index = bisect.bisect_right(curve.temperature_C, left) - 1
            increments.append(_scaled_product(curve.slopes[index], right - left))
        try:
            return math.fsum(increments)
        except OverflowError as error:
            raise ContractError("direct enthalpy increment exceeds binary64 range") from error

    def _increment_unchecked(self, start_temperature_C: float,
                             end_temperature_C: float) -> float:
        if start_temperature_C == end_temperature_C:
            return 0.0
        if start_temperature_C > end_temperature_C:
            return -self._increment_unchecked(end_temperature_C, start_temperature_C)
        if self._density is not None:
            value = self._primitive_increment_positive(start_temperature_C, end_temperature_C)
        else:
            value = self._direct_increment_positive(start_temperature_C, end_temperature_C)
        return _require_normal_result(value, "enthalpy increment_J_m3")

    def enthalpy(self, temperature_C: float) -> float:
        """Reference-normalized H(T), using local subinterval integration."""
        temperature = self._check_temperature(temperature_C)
        reference = self._table.reference_temperature_C
        if temperature == reference:
            return 0.0
        return self._increment_unchecked(reference, temperature)

    def enthalpy_change(self, start_temperature_C: float, end_temperature_C: float) -> float:
        """Accepted-path enthalpy change; HEATING_ONLY rejects accepted cooling."""
        start = self._check_temperature(start_temperature_C, "start_temperature_C")
        end = self._check_temperature(end_temperature_C, "end_temperature_C")
        self.check_accepted_transition(start, end)
        return self._increment_unchecked(start, end)

    def trial_enthalpy_change(self, accepted_temperature_C: float,
                              trial_temperature_C: float) -> float:
        """Pure Newton trial increment; lower-temperature trials do not commit history."""
        self._check_temperature(accepted_temperature_C, "accepted_temperature_C")
        trial = self._check_temperature(trial_temperature_C, "trial_temperature_C")
        return self._increment_unchecked(accepted_temperature_C, trial)

    def check_accepted_transition(self, previous_temperature_C: float,
                                  new_temperature_C: float) -> None:
        previous = self._check_temperature(previous_temperature_C, "previous_temperature_C")
        new = self._check_temperature(new_temperature_C, "new_temperature_C")
        if self.history_policy == "HEATING_ONLY" and new < previous:
            raise ContractError("HEATING_ONLY accepted temperature transition cannot cool")

    def differential_capacity(self, temperature_C: float, *, side: str | None = None) -> float:
        temperature = self._check_temperature(temperature_C)
        self._check_side(side, temperature, self._domain)
        return self._capacity(temperature, side)

    def secant_capacity(self, start_temperature_C: float, end_temperature_C: float,
                        *, side: str | None = None) -> float:
        start = self._check_temperature(start_temperature_C, "start_temperature_C")
        end = self._check_temperature(end_temperature_C, "end_temperature_C")
        if start == end:
            return self.differential_capacity(end, side=side)
        if side is not None:
            raise ContractError("side applies only to a zero-increment secant")
        delta_enthalpy = self.enthalpy_change(start, end)
        result = delta_enthalpy / (end - start)
        return _require_normal_result(result, "secant_capacity_J_m3K", positive=True)

    def trial_secant_capacity(self, accepted_temperature_C: float,
                               trial_temperature_C: float, *, side: str | None = None) -> float:
        accepted = self._check_temperature(accepted_temperature_C, "accepted_temperature_C")
        trial = self._check_temperature(trial_temperature_C, "trial_temperature_C")
        if accepted == trial:
            return self.differential_capacity(trial, side=side)
        if side is not None:
            raise ContractError("side applies only to a zero-increment trial secant")
        delta_enthalpy = self._increment_unchecked(accepted, trial)
        result = delta_enthalpy / (trial - accepted)
        return _require_normal_result(result, "trial_secant_capacity_J_m3K", positive=True)

    def evaluate(self, temperature_C: float, *, side: str | None = None
                 ) -> Float64ThermalPropertyPoint:
        temperature = self._check_temperature(temperature_C)
        self._check_side(side, temperature, self._domain)
        conductivity = _require_normal_result(
            self._conductivity.at(temperature), "conductivity_W_mK", positive=True)
        if self._density is None:
            density = None
            specific_heat = None
        else:
            density = _require_normal_result(
                self._density.at(temperature), "density_kg_m3", positive=True)
            specific_heat = _require_normal_result(
                self._specific_heat.at(temperature), "specific_heat_J_kgK", positive=True)
        capacity = self._capacity(temperature, side)
        enthalpy = self.enthalpy(temperature)
        conductivity_slope = self._conductivity_slope(temperature, side)
        if not math.isfinite(conductivity_slope):
            raise ContractError("conductivity slope is nonfinite")
        return Float64ThermalPropertyPoint(
            temperature, conductivity, density, specific_heat, capacity, enthalpy,
            conductivity_slope)

    def evaluate_trial_point(self, accepted_temperature_C: float, trial_temperature_C: float,
                             *, side: str | None = None) -> Float64ThermalPropertyPoint:
        """Evaluate a trial point without changing accepted state or history."""
        self._check_temperature(accepted_temperature_C, "accepted_temperature_C")
        return self.evaluate(trial_temperature_C, side=side)

    def audit_record(self) -> dict[str, object]:
        """Return deterministic admission and identity metadata for a test receipt."""
        return {
            "schema": KERNEL_SCHEMA,
            "version": KERNEL_VERSION,
            "resolved_material_sha256": self.resolved_material_sha256,
            "thermal_property_table_sha256": self.thermal_property_table_sha256,
            "kernel_sha256": self.kernel_sha256,
            "temperature_range_C": list(self.temperature_range_C),
            "storage_authority": self.storage_authority,
            "history_policy": self.history_policy,
            "capacity_min_exact": str(self.capacity_bounds_exact[0]),
            "capacity_max_exact": str(self.capacity_bounds_exact[1]),
            "min_normal_hex": MIN_NORMAL.hex(),
            "max_finite_hex": MAX_FINITE.hex(),
            "min_subnormal_hex": MIN_SUBNORMAL.hex(),
        }
