"""Compatibility import for firedesign.model.results._ambient_review_html."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.results._ambient_review_html")
