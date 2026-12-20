"""Compatibility alias for the generic FEM implementation."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("structdesignpy.assembly.element_group")
