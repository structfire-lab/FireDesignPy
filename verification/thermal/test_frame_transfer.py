from dataclasses import replace

import pytest
from firedesign.model.structural_fire.planar_fibers import capture_steel_fibers

from verification.thermal.frame_case import FrameCase
from verification.thermal.frame_transfer import audit, prepare, trace

BASE = FrameCase((10000.0, 8000.0), ((500, 350, 200), None), (None, (100, 200), None))


def test_exposed_column_and_one_span():
    a, b = (list(trace(replace(BASE, reverse=flag), donor=2)) for flag in (False, True))
    assert a[-1]["max_C"] > 20.0
    for x, y in zip(a, b, strict=True):
        assert x["points"] == 168
        assert sum(x[f"B{i}_Y_N"] for i in range(3)) == pytest.approx(
            18000.0, abs=1.0e-6
        )
        for k in ("B1_X_N", "B1_Y_N", "B1_M_Nm", "M0_uy_mm", "M1_uy_mm"):
            assert x[k] == pytest.approx(y[k], abs=1.0e-8)


def test_isolated_reference_and_history_rejection():
    case = FrameCase((10000.0,), ((500, 350, 200),), (None, None))
    tr, means = prepare(case, donor=2)
    session = tr.binding.analysis
    step = tr.advance_ambient(1.0, parent=session.committed, strict_balance=True)
    response = capture_steel_fibers(tr, step)
    assert audit(case, means, response, 0)["max_C"] == 20.0
    fiber = response.fibers[0]
    for patch in (
        {"temperature_C": 45.0},
        {"y_m": -fiber.y_m},
        {"strain_thermal": 0.005},
    ):
        corrupted = replace(
            response, fibers=(replace(fiber, **patch), *response.fibers[1:])
        )
        with pytest.raises(AssertionError):
            audit(case, means, corrupted, 0)
    assert session.committed is step.state


def test_uniform_stations_and_shared_column_symmetry():
    case = FrameCase(
        (10000.0, 10000.0), ((500.0, 500.0, 500.0),) * 2, (None, None, None)
    )
    rows = list(trace(case, donor=2))
    for row in rows:
        assert row["M0_uy_mm"] == pytest.approx(row["M1_uy_mm"], abs=1.0e-10)
        assert row["B1_X_N"] == pytest.approx(0.0, abs=1.0e-6)
        assert row["B1_M_Nm"] == pytest.approx(0.0, abs=1.0e-6)
    assert rows[-1]["max_C"] > 20.0


def test_radiant_nondefault_time_grid():
    times = (0.0, 30.0, 60.0)
    a = list(trace(BASE, donor=2, times_s=times, emissivity=0.7))
    b = list(trace(BASE, donor=2, times_s=times))
    assert tuple(r["time_s"] for r in a) == times
    assert a[-1]["max_C"] > b[-1]["max_C"] > 20
    with pytest.raises(ValueError):
        prepare(BASE, emissivity=1.2)
    with pytest.raises(ValueError):
        prepare(BASE, times_s=(10.0, 20.0))


def test_chord_offset_rigid_motion():
    from verification.thermal.frame_transfer import chord_offset

    assert chord_offset((3.0, 2.0), (4.0, 3.0), (5.0, 4.0)) == pytest.approx(0.0)
    assert chord_offset((0.0, 3.0), (1.0, 2.9), (2.0, 3.0)) == pytest.approx(-0.1)
    assert chord_offset((0.0, 0.0), (1.0, 2.0), (2.0, 2.0)) == pytest.approx(2**-0.5)
    with pytest.raises(ValueError):
        chord_offset((0.0, 0.0), (0.0, 1.0), (0.0, 0.0))
