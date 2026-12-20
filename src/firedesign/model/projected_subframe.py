"""Compatibility import for firedesign.model.thermal_transfer.projected_subframe."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.thermal_transfer.projected_subframe")
