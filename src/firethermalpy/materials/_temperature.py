"""Temperature range shared by the steel and concrete code laws."""

import numpy as np


def _temperature(t):
    t = np.asarray(t, float)
    if not np.isfinite(t).all() or np.any((t < 20) | (t > 1200)):
        raise ValueError("code law range 20 to 1200 C")
    return t
