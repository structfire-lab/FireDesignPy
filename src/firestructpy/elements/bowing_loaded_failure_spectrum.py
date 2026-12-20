"""Compatibility import for firestructpy.elements.bowing.loaded_failure_spectrum."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.bowing.loaded_failure_spectrum")
