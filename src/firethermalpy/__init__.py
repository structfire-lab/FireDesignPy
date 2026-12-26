"""FireThermalPy sectional heat-transfer engine."""

from .fire import TabulatedFire, iso834
from .section import (
    MaterialTable,
    RobinRadiation,
    StepFailure,
    ThermalMesh,
    ThermalSolver,
)
from .thermal_properties_float64 import (
    Float64ThermalPropertyKernel,
    Float64ThermalPropertyPoint,
)

__version__ = "0.1.0rc7"

__all__ = [
    "Float64ThermalPropertyKernel",
    "Float64ThermalPropertyPoint",
    "MaterialTable",
    "RobinRadiation",
    "StepFailure",
    "TabulatedFire",
    "ThermalMesh",
    "ThermalSolver",
    "iso834",
]
