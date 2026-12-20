"""Compatibility import for firedesign.model.geometry.section_library."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.geometry.section_library")
