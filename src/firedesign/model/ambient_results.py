"""Compatibility import for firedesign.model.results.ambient_results."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.results.ambient_results")
