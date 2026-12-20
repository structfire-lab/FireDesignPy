"""Compatibility import for firedesign.model.ambient.connections."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.ambient.connections")
