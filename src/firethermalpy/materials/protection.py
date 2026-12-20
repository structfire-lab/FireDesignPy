"""Intact protection layers for 1D checks and section table handoff."""

from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real

import numpy as np

from ..material_registry import compute_material_digest
from .catalog import ThermalRecord


def _positive(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError("expected a positive finite quantity")
    return float(value)


@dataclass(frozen=True, slots=True)
class ProtectionLayer:
    """Use actual thickness in meters. Falloff and contact belong to the boundary model."""

    record: ThermalRecord
    thickness_m: float

    def __post_init__(self):
        if type(self.record) is not ThermalRecord or self.record.family not in (
            "gypsum_board",
            "sprayed_fireproofing",
        ):
            raise ValueError("a protection material record is required")
        object.__setattr__(self, "thickness_m", _positive(self.thickness_m))

    @property
    def digest(self) -> str:
        return compute_material_digest(
            {
                "schema": "protection/1",
                "record": self.record.digest,
                "thickness_m": self.thickness_m,
            }
        )

    def resistance(self, temperature_C: float) -> float:
        """Uniform-temperature conduction resistance (m² K/W) without surface films."""
        self.record.require_range(temperature_C, temperature_C)
        return self.thickness_m / float(self.record.review(temperature_C)[0])

    def stored_energy_change(self, start_C: float, end_C: float) -> float:
        """Compare two uniform states (J/m²) using the supplied reference-volume enthalpy."""
        self.record.require_range(start_C, start_C)
        self.record.require_range(end_C, end_C)
        h = self.record.review([start_C, end_C])[2]
        return float(h[1] - h[0]) * self.thickness_m

    def steady_flux(self, front_C: float, back_C: float) -> float:
        """Steady 1D Fourier flux (W/m²), positive from front to back, with no internal source."""
        self.record.require_range(front_C, front_C)
        self.record.require_range(back_C, back_C)
        low, high = sorted((front_C, back_C))
        table = self.record._snapshot()
        knots = table.temperature_C
        points = np.r_[low, knots[(knots > low) & (knots < high)], high]
        k = table.at(points)[0]
        # q * thickness = integral(k dT). Trapezoids are exact for linear segments.
        area = fsum(np.diff(points) * (0.5 * k[:-1] + 0.5 * k[1:]))
        return (area if front_C >= back_C else -area) / self.thickness_m


@dataclass(frozen=True, slots=True)
class RoomTemperatureCheck:
    """Derived room-temperature values only. No high-temperature extrapolation."""

    density_kg_m3: float
    apparent_conductivity_W_mK: float


def board_certificate_check(
    thickness_m: float, mass_per_area_kg_m2, resistance_m2K_W: float
) -> RoomTemperatureCheck:
    """Compute apparent conductivity and mean density from an intact board coupon."""
    depth = _positive(thickness_m)
    resistance = _positive(resistance_m2K_W)
    masses = tuple(_positive(mass) for mass in mass_per_area_kg_m2)
    if not masses:
        raise ValueError("at least one surface mass observation is required")
    return RoomTemperatureCheck(fsum(masses) / len(masses) / depth, depth / resistance)
