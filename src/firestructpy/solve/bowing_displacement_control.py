"""Compatibility import for firestructpy.solve.continuation.bowing_displacement_control."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.continuation.bowing_displacement_control")
