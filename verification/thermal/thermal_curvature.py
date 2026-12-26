"""Independent thermal strain reference for the heated frame."""

import numpy as np


def strain(t):
    # BS EN 1993-1-2:2024 (5.7), expressed relative to 20 °C.
    if not np.all(np.isfinite(t)) or np.min(t) < 20 or np.max(t) >= 750:
        raise ValueError("expected low-temperature branch")
    return (t - 20) * (1.2e-5 + 4e-9 * (t + 20))
