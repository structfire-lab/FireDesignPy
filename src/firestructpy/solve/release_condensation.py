"""Compatibility import for firestructpy.solve.releases.release_condensation."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.releases.release_condensation")
