"""FireThermalPy sectional heat-transfer engine."""

from .fire import TabulatedFire, iso834
from .section import MaterialTable, RobinRadiation, StepFailure, ThermalMesh, ThermalSolver
from .thermal_properties_float64 import Float64ThermalPropertyKernel, Float64ThermalPropertyPoint

__version__ = '0.1.0rc5'

__all__ = [
    "MaterialTable",
    "RobinRadiation",
    "StepFailure",
    "ThermalMesh",
    "ThermalSolver",
    "TabulatedFire",
    "iso834",
    "Float64ThermalPropertyKernel",
    "Float64ThermalPropertyPoint",
]
