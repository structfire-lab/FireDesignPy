"""Compatibility import for firestructpy.elements.connections.linear_spring3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.connections.linear_spring3d")
