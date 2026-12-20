"""Compatibility import for firestructpy.solve.continuation.limit_event."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.continuation.limit_event")
