"""Compatibility import for firedesign.model.thermal_transfer.section_history."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.thermal_transfer.section_history")
