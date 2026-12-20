"""Compatibility import for firedesign.model.ambient.adaptive_analysis."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.ambient.adaptive_analysis")
