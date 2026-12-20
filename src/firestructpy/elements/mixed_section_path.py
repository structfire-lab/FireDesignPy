"""Compatibility import for firestructpy.elements.mixed.section_path."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.mixed.section_path")
