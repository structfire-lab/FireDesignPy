"""Compatibility import for firestructpy.elements.connections.released_fiber3d."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.connections.released_fiber3d")
