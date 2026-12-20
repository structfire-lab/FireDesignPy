"""Compatibility import for firedesign.model.results.ambient_result_review."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.results.ambient_result_review")
