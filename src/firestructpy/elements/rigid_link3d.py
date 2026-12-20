"""Compatibility path for the existing spatial research module.

Status: research module (see docs/development/MODULE_STATUS.json).
"""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("structdesignpy.core.kinematics.rigid_link")
