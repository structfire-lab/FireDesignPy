"""Compatibility import for firestructpy.solve.releases.linear_link_release3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.releases.linear_link_release3d")
