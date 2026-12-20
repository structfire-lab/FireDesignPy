"""Evaluate material properties at a prescribed temperature using SI units."""

from firestructpy.materials.concrete import ConcreteEnvelope
from firestructpy.materials.steel import SteelEnvelope, thermal_strain
from firethermalpy.materials.steel_eurocode import steel


def evaluate(temperature_C):
    fy = SteelEnvelope(355e6).properties(temperature_C).fy
    fc = ConcreteEnvelope(30e6).properties(temperature_C).fc
    conductivity, density, capacity = steel(temperature_C)
    return {
        "steel_yield_MPa": fy / 1e6,
        "concrete_strength_MPa": fc / 1e6,
        "free_elongation_mm_per_m": thermal_strain(temperature_C) * 1000,
        "steel_conductivity_W_mK": float(conductivity),
        "steel_density_kg_m3": float(density),
        "steel_heat_capacity_J_kgK": float(capacity),
    }


if __name__ == "__main__":
    for t in (20, 400, 600):
        print(t, "degC", evaluate(t))
