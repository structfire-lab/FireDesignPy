"""Independent cold-branch integration and preservation of the hot-table bytes."""

from functools import partial

import numpy as np
import pytest

from firethermalpy.materials import code_table, concrete, steel


@pytest.mark.parametrize(
    "start,step", [(0, 0.25), (7.3, 0.7), (19.5, 5), (np.nextafter(20.0, 0.0), 0.05)]
)
def test_subambient_table(start, step):
    hot = code_table(steel, step)
    tab = code_table(steel, step, ambient_lower_C=start, ambient_extension="steel_polynomial")
    count = len(hot.temperature_C)
    for name in ("temperature_C", "conductivity", "capacity", "enthalpy"):
        assert getattr(tab, name)[-count:].tobytes() == getattr(hot, name).tobytes()
    t = tab.temperature_C[:-count]
    assert t[0] == start
    assert (np.diff(tab.enthalpy) > 0).all()
    # Factored exact definite integral of the cubic heat capacity, in J/m3.
    integral = (
        7850
        * (t - 20)
        * (
            425
            + 0.773 * (t + 20) / 2
            - 0.00169 * (t**2 + 20 * t + 400) / 3
            + 2.22e-6 * (t + 20) * (t * t + 400) / 4
        )
    )
    np.testing.assert_allclose(tab.enthalpy[:-count], integral, rtol=2.0e-14, atol=0.0)
    np.testing.assert_allclose(tab.conductivity[:-count], 54 - 0.0333 * t)
    np.testing.assert_allclose(
        tab.capacity[:-count], 7850 * (425 + 0.773 * t - 0.00169 * t * t + 2.22e-6 * t**3)
    )
    with pytest.raises(ValueError):
        tab.at(np.nextafter(start, -np.inf))
    with pytest.raises(ValueError):
        steel(start)
    np.testing.assert_allclose(
        tab.trial_enthalpy_change(start, 21.0), -tab.trial_enthalpy_change(21.0, start)
    )
    assert tab.trial_enthalpy_change(start, 20.0) > 0


@pytest.mark.parametrize(
    "law,start,mode",
    [
        (steel, None, "steel_polynomial"),
        (concrete, 0, "steel_polynomial"),
        (partial(steel), 0, "steel_polynomial"),
        (steel, 0, "extrapolate"),
        (steel, 0, None),
        (steel, 0, True),
        (steel, -1, "steel_polynomial"),
        (steel, 20, "steel_polynomial"),
    ],
)
def test_steel_only(law, start, mode):
    with pytest.raises(ValueError):
        code_table(law, ambient_lower_C=start, ambient_extension=mode)


def test_hold_is_still_default():
    x = code_table(steel, ambient_lower_C=0)
    y = code_table(steel, ambient_lower_C=0, ambient_extension="hold")
    for name in ("temperature_C", "conductivity", "capacity", "enthalpy"):
        assert getattr(x, name).tobytes() == getattr(y, name).tobytes()
    assert x.at(0.0)[0] == x.at(20.0)[0]
