"""Check a synthetic table without reading a solver output file."""

from dataclasses import replace

import pytest

from examples.thermal.face_inputs import energy_per_area, sample


def test_signed_energy_by_face():
    table = sample()
    assert energy_per_area(table) == {"bottom": 900, "side": -80}
    assert tuple(table.at_end(2)) == (300, -100)


@pytest.mark.parametrize(
    "change",
    [
        {"faces": ("side", "bottom")},
        {"reference_C": 30},
        {"edges_s": [0, 2, 4]},
        {"edges_s": [0, 2], "values": [[300, -100]]},
    ],
)
def test_well_formed_but_wrong_for_this_example(change):
    table = replace(sample(), **change)
    with pytest.raises(ValueError):
        energy_per_area(table)


@pytest.mark.parametrize(
    "change",
    [
        {"values": [[300], [100]]},
        {"unit": "kW/m2"},
        {"statistic": "instantaneous"},
        {"sign": "outward"},
    ],
)
def test_invalid_table(change):
    with pytest.raises(ValueError):
        replace(sample(), **change)
