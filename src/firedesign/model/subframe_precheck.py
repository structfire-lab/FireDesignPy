"""Compatibility import for firedesign.model.structural_fire.subframe_precheck."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.structural_fire.subframe_precheck")
