"""Compatibility import for firestructpy.elements.connections.release_scalar_ambient."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.connections.release_scalar_ambient")
