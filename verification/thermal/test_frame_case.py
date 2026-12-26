from dataclasses import replace

import pytest

from verification.thermal.frame_case import FrameCase

CASE = FrameCase((10000.0, 8000.0), ((500, 350, 200), None), (None, (100, 200), None))


def test_shared_roof():
    nodes, lines = CASE.geometry()
    assert len(nodes) == 8 and len(lines) == 7
    assert sum("R1" in line[:2] for line in lines.values()) == 3
    assert lines["C1"] == ("B1", "R1", (100, 200))
    flip = replace(CASE, reverse=True).geometry()[1]
    assert flip["H0_1"] == ("R1", "M0", (200, 350))
    assert flip["H1_0"] == ("M1", "R1", None)
    assert flip["C1"] == lines["C1"]


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("loads_N", (0.0, 4.0)),
        ("loads_N", (True, 5.0)),
        ("loads_N", (float("nan"), 1)),
        ("columns_C", (None, None)),
        ("beams_C", ((200, 300), None)),
        ("beams_C", ((20, 19, 30), None)),
        ("columns_C", (None, [20, 50], None)),
        ("connection", "spring"),
        ("parts", True),
        ("reverse", 1),
    ],
)
def test_reject_incomplete_or_unsupported(name, bad):
    with pytest.raises(ValueError):
        replace(CASE, **{name: bad})
