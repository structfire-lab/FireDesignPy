"""Compatibility import for firestructpy.elements.bowing.loaded_cut_diagnostics."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.bowing.loaded_cut_diagnostics")
