"""Compatibility import for firestructpy.elements.bowing.distributed_work."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.elements.bowing.distributed_work")
