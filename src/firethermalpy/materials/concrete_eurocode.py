"""Research thermal properties for concrete. Return k [W/(m K)], rho [kg/m3], cp [J/(kg K)]."""

import numpy as np

from ._temperature import _temperature


def concrete(t, conductivity="upper", moisture_percent=0, density="linear"):
    """Research options compared with BS EN 1994-1-2:2026, Section 5.

    The legacy options retain their original ranges and moisture profile.
    The 10% option requires evidence. No drying or transport model is used.
    """
    t = _temperature(t)
    q = t / 100
    # BS EN 1994-1-2:2026, (5.8) and (5.10), W/(m K). The 2026 law uses
    # (5.9) between 140 and 160 C. These legacy full-range curves and their
    # arithmetic mean omit that transition.
    upper = 2 - 0.2451 * q + 0.0107 * q * q
    lower = 1.36 - 0.136 * q + 0.0057 * q * q
    if (
        conductivity not in ("upper", "lower", "mean")
        or moisture_percent not in (0, 3, 10)
        or density not in ("linear", "constant")
    ):
        raise ValueError("unsupported concrete option")
    k = {"upper": upper, "lower": lower, "mean": (upper + lower) / 2}[conductivity]
    # Compare BS EN 1994-1-2:2026, (5.21)-(5.24), kg/m3. Both options here
    # predate the piecewise density loss relative to the density at 20 C.
    rho = 2354 - 23.47 * q if density == "linear" else np.full_like(t, 2300.0)
    # BS EN 1994-1-2:2026, (5.13)-(5.16), dry specific heat in J/(kg K).
    # Peak values follow (5.19)-(5.20). The local 100-115 C ramp differs
    # from the optional plateau described with (5.17)-(5.20).
    cp = np.interp(t, [20, 100, 200, 400, 1200], [900, 900, 1000, 1100, 1100])
    if moisture_percent:
        peak = {3: 2020.0, 10: 5600.0}[moisture_percent]
        cp = np.where((t >= 100) & (t <= 200), np.interp(t, [100, 115, 200], [900, peak, 1000]), cp)
    return k, rho, cp
