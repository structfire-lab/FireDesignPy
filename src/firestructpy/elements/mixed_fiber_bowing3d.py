"""Compatibility import for firestructpy.elements.mixed.fiber_bowing3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.mixed.fiber_bowing3d")
