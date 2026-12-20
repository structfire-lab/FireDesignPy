"""Compatibility import for firestructpy.elements.connections.release_virgin_screen."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.connections.release_virgin_screen")
