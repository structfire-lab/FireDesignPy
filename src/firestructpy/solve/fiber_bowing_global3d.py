"""Compatibility import for firestructpy.solve.spatial.fiber_bowing_global3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.spatial.fiber_bowing_global3d")
