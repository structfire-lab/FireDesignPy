"""Compatibility import for firestructpy.solve.spatial.rigid_link_reduction3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.spatial.rigid_link_reduction3d")
