"""Compatibility path for elastic bowing.

Status: research module (see docs/development/MODULE_STATUS.json).
"""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("structdesignpy.elements.elastic_bowing")
