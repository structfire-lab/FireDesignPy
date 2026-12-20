"""Compatibility import for firedesign.model.structural_fire.planar_actions."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("firedesign.model.structural_fire.planar_actions")
