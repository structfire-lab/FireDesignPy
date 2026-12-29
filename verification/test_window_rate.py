"""Check physical intervals and reporting of interrupted observations."""

import pytest

from firedesign.response import screen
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
