"""Compatibility import for firestructpy.solve.releases.local_release."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firestructpy.solve.releases.local_release")
