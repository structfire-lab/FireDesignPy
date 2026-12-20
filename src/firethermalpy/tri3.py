"""Compatibility re-exports for the pre-section FireThermalPy TRI3 API.

New code should import from :mod:`firethermalpy.section`. This module remains available for
one minor version so historical callers and saved validation runners keep working.
"""
from .section import MaterialTable, RobinRadiation, StepFailure, ThermalMesh, ThermalSolver

__all__ = ["MaterialTable", "ThermalMesh", "RobinRadiation", "ThermalSolver", "StepFailure"]
