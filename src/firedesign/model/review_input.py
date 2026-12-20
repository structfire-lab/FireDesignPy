"""Compatibility import for firedesign.model.results.review_input."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.results.review_input")
