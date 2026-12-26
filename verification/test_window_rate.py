"""Check physical intervals and reporting of interrupted observations."""

import pytest

from firedesign.response import screen
from verification.thermal.frame_case import FrameCase


def test_interval_order():
    for rev in (True, False):
        case = FrameCase(
            (1000.0,),
            ((400.0,) * 3,),
            (None, None),
            reverse=rev,
            windows_m=((0.5, 1.5),),
        )
        nodes, lines = case.geometry()
        hot = [sorted((nodes[a][0], nodes[b][0])) for a, b, t in lines.values() if t]
        assert hot == [[0.5, 1.0], [1.0, 1.5]]


@pytest.mark.parametrize(
    "span",
    [
        None,
        (-0.5, 1.0),
        (0.0, 2.5),
        (0.1, 1.0),
        (1.0, 1.0),
        (1.0, 0.0),
        (True, 2.0),
        (0.0, float("nan")),
    ],
)
def test_bad_window(span):
    with pytest.raises(ValueError):
        FrameCase((1000.0,), ((400.0,) * 3,), (None, None), windows_m=(span,))


def test_different_stations_rejected():
    with pytest.raises(ValueError):
        FrameCase(
            (1000.0,), ((400.0, 450.0, 400.0),), (None, None), windows_m=((0.0, 1.0),)
        )


def test_irregular_reversal():
    r = screen(
        [(90.0, 0.0), (45.0, -2.0), (0.0, 0.0), (15.0, -0.25)],
        limit_mm=1.0,
        rate_mm_min=3.0,
        completed=True,
    )
    assert r.first_joint_interval_s == r.first_rate_interval_s == (15.0, 45.0)
    assert r.max_downward_mm_min == 3.5
    assert r.deflection.time_s == pytest.approx(15.0 + 30.0 * 0.75 / 1.75)


def test_stop():
    r = screen([(0.0, 0.0)], limit_mm=1.0, rate_mm_min=0.1, completed=False)
    assert r.deflection.status == "interrupted" and r.max_downward_mm_min is None
    r = screen(
        [(0.0, -1.0), (60.0, -0.5)], limit_mm=1.0, rate_mm_min=0.1, completed=False
    )
    assert (
        r.deflection.status == "already_at_limit" and r.first_joint_interval_s is None
    )
    assert r.max_downward_mm_min == 0


@pytest.mark.parametrize("v", [0.0, -1.0, float("inf"), float("nan"), False])
def test_invalid_rate(v):
    with pytest.raises(ValueError):
        screen([(0.0, 0.0)], limit_mm=1.0, rate_mm_min=v, completed=True)


@pytest.mark.parametrize("strict,expected", [(True, None), (False, (0.0, 60.0))])
def test_exact_threshold(strict, expected):
    r = screen(
        [(0.0, -10.0), (60.0, -10.3)],
        limit_mm=10.1,
        rate_mm_min=0.3,
        strict=strict,
        completed=True,
    )
    assert r.max_downward_mm_min == 0.3 and r.first_joint_interval_s == expected
    t = screen(
        [(0.0, 0.0), (60.0, -4.0)],
        limit_mm=4.0,
        rate_mm_min=1.0,
        strict=strict,
        completed=True,
    )
    assert t.deflection.time_s == 60.0 and t.first_joint_interval_s == expected


@pytest.mark.parametrize("n", [True, 0, 3, 1.5])
def test_column_parts(n):
    with pytest.raises(ValueError):
        FrameCase((1000.0,), (None,), (None, None), column_parts=n)


def test_rejected_flags_and_extreme_rate():
    with pytest.raises(ValueError):
        screen([(0.0, 0.0)], limit_mm=1.0, rate_mm_min=1.0, completed=True, strict=1)
    with pytest.raises(ValueError):
        screen(
            [(0.0, 0.0), (1.0e-300, -1.0e300)],
            limit_mm=1.0,
            rate_mm_min=1.0,
            completed=True,
        )
