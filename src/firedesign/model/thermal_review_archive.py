"""Compatibility import for firedesign.model.results.thermal_review_archive."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.results.thermal_review_archive")
