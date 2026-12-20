"""Compatibility import for firedesign.model.ambient.adapter."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.ambient.adapter")
