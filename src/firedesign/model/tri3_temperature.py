"""Compatibility import for firedesign.model.thermal_transfer.tri3_temperature."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.thermal_transfer.tri3_temperature")
