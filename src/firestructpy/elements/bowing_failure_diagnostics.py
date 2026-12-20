"""Compatibility import for firestructpy.elements.bowing.failure_diagnostics."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.bowing.failure_diagnostics")
