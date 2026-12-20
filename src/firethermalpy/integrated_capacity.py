"""Compatibility import for firethermalpy.materials.integrated_capacity."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firethermalpy.materials.integrated_capacity")
