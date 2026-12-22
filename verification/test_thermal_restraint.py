"""Analytical and regression checks for the prescribed-temperature examples."""

from math import atan, hypot

import pytest

from examples.results.thermal_restraint import blocked_bar, cases, solve


def test_blocked_bar():
    # Thermal strain and modulus reduction at 400 C. The elastic extrapolation
    # exceeds the proportional limit. Only the history column advances state.
    path = blocked_bar()
    assert len(path) == 59
    row = next(r for r in path if r["temperature_C"] == 400)
    expansion = 12e-6 * 400 + 4e-9 * 400**2 - 2.416e-4
    assert row["elastic_N"] == pytest.approx(-0.01 * 200e9 * 0.7 * expansion)
    assert row["history_N"] == pytest.approx(-2711621.607, abs=0.01)
    assert next(r["temperature_C"] for r in path if r["plastic"] > 0) == 160
    for r in path:
        assert r["envelope_N"] == pytest.approx(r["history_N"], abs=1e-6)
        assert r["elastic_N"] <= r["history_N"] + 1e-6


@pytest.mark.parametrize("co", [False, True])
def test_fixed_beam(co):
    a, EA, EI = 2.0, 2e9, 2e7
    for r in solve(corotational=co):
        v = r["mid_mm"] / 1000
        T = r["beam_C"]
        eps = (T - 20) * (12e-6 + 4e-9 * (T + 20))
        assert r["max_plastic"] == 0
        if co:
            # Differentiate half-beam energy at zero end rotations. Rationalize
            # the chord extension to retain small displacements near zero.
            length = hypot(a, v)
            axial = EA * (v * v / (a * (length + a)) - eps)
            internal = 2 * (axial * v / length + 12 * EI * atan(v / a) / length**2)
        else:
            internal = 192 * EI * v / (2 * a) ** 3
            assert r["left_N"] == pytest.approx(EA * eps, abs=1e-6)
        assert abs(internal + r["load_N"]) < 1e-6


@pytest.fixture(scope="module")
def portals():
    return {(tag, order): rows for tag, order, rows in cases()}


def test_reactions_and_phases(portals):
    for (tag, order), rows in portals.items():
        assert [r["generation"] for r in rows] == list(range(1, 22))
        for i, r in enumerate(rows):
            t = 3 * i
            p = min(30, max(0, t - (30 if order == "heat" else 0)))
            h = min(30, max(0, t - (30 if order == "load" else 0)))
            factor = (
                p / 30 if tag != "pulse" else (p / 15 if p <= 15 else 1 - (p - 15) / 20)
            )
            load = factor * (10000 if tag == "elastic" else 400000)
            assert r["time_s"] == t
            assert r["beam_C"] == pytest.approx(
                20 + h * (80 if tag == "elastic" else 480) / 30
            )
            assert r["load_N"] == pytest.approx(load)
            assert abs(r["left_N"] + r["right_N"]) < 1e-6
            assert abs(r["left_vertical_N"] - load / 2) < 1e-6
            assert abs(r["right_vertical_N"] - load / 2) < 1e-6
            assert abs(r["left_Nm"] + r["right_Nm"]) < 1e-6


def test_path_dependence(portals):
    # Matched final conditions, different histories. These are regression
    # targets for this discretization, not general path independence.
    for tag, points in (("elastic", 0), ("ramp", 8)):
        first, second = (portals[tag, o][-1] for o in ("load", "heat"))
        assert first["mid_mm"] == pytest.approx(second["mid_mm"], abs=1e-7)
        assert first["plastic_count"] == second["plastic_count"] == points
    for order, expected, n in (("load", 1.040950, 0), ("heat", -1.964087, 8)):
        end = portals["pulse", order][-1]
        assert (end["beam_C"], end["load_N"]) == (500.0, 100000.0)
        assert end["plastic_count"] == n
        assert end["mid_mm"] == pytest.approx(expected, abs=1e-6)


def test_missing_knots_rejected():
    with pytest.raises(ValueError, match="knot"):
        solve(step_s=6, unload=True)
