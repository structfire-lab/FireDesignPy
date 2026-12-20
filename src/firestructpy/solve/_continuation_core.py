"""Compatibility import for firestructpy.solve.continuation._continuation_core."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.continuation._continuation_core")
