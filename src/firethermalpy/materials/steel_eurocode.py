"""Research thermal properties for steel. Return k [W/(m K)], rho [kg/m3], cp [J/(kg K)]."""

import numpy as np

from ._temperature import _temperature


def _steel_properties(t):
    """Evaluate the common polynomials after the caller checks its own domain."""
    # Compare BS EN 1994-1-2:2026, (5.3)-(5.6). The steel law above
    # selects the higher-temperature interval at 600, 735 and 900 C.
    cp = np.select(
        [t < 600, t < 735, t < 900],
        [
            425 + 0.773 * t - 0.00169 * t * t + 2.22e-6 * t**3,
            666 + 13002 / np.maximum(738 - t, 1e-6),
            545 + 17820 / np.maximum(t - 731, 1e-6),
        ],
        default=650.0,
    )
    # Compare BS EN 1994-1-2:2026, (5.1)-(5.2) and (5.7), for k and rho.
    # This implementation takes the constant conductivity branch at 800 C.
    return np.where(t < 800, 54 - 0.0333 * t, 27.3), np.full_like(t, 7850.0), cp


def steel(t):
    """BS EN 1993-1-2:2024 5.2.1.2-4; ordinary structural steel."""
    return _steel_properties(_temperature(t))
