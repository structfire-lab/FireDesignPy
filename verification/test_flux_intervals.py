"""Synthetic energy, time support, face and input checks."""

from dataclasses import replace

import numpy as np
import pytest

from fireexchange.intervals import MeanHeatFlux


def sample():
    return MeanHeatFlux(
        [0, 2, 5],
        [[100, -30], [400, 20]],
        ("south", "east"),
        20,
        "W/m2",
        "inward",
        "interval_mean",
    )


def test_signed_windows_and_restart():
    src = sample()
    out = src.rebin([0, 3, 5])
    np.testing.assert_allclose(out.values, [[200, -40 / 3], [400, 20]])
    assert out.faces == src.faces and out.reference_C == 20
    np.testing.assert_allclose(np.diff(out.edges_s) @ out.values, [1400, 0], atol=1e-12)
    np.testing.assert_allclose(src.rebin([1, 4]).values, [[300, 10 / 3]])
    a, b = src.rebin([0, 1.25]), src.rebin([1.25, 5])
    np.testing.assert_allclose(
        1.25 * a.values + 3.75 * b.values, [[1400, 0]], atol=1e-12
    )
    np.testing.assert_array_equal(src.rebin(src.edges_s).values, src.values)


def test_irregular_clock():
    rng = np.random.default_rng(481)
    t = np.r_[0, np.cumsum(rng.uniform(0.01, 3, 500))]
    x = rng.uniform(-400, 1300, (500, 2))
    src = replace(sample(), edges_s=t, values=x)
    dst = np.r_[0, np.sort(rng.uniform(0, t[-1], 97)), t[-1]]
    scale = np.maximum(1, abs(np.diff(t) @ x))
    assert (
        max(abs(np.diff(dst) @ src.rebin(dst).values - np.diff(t) @ x) / scale) < 1e-10
    )
    x[:] = 0
    t[:] = 0
    assert src.values.any() and src.edges_s[-1] > 0
    with pytest.raises(ValueError):
        src.values.setflags(write=True)


def test_end_support():
    np.testing.assert_array_equal(sample().at_end(2), [100, -30])
    np.testing.assert_array_equal(sample().at_end(np.nextafter(2.0, 3.0)), [400, 20])
    np.testing.assert_array_equal(sample().at_end(5), [400, 20])


@pytest.mark.parametrize("edge", [0, -1, 5.1, True, np.nan, [1]])
def test_bad_end(edge):
    with pytest.raises(ValueError):
        sample().at_end(edge)


@pytest.mark.parametrize(
    "edges", [[0, 6], [2, 1], [0, 2, 2], [0], [0, np.inf], [-1, 1], [False, 2]]
)
def test_bad_clock(edges):
    with pytest.raises(ValueError):
        sample().rebin(edges)


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "kW/m2"},
        {"sign": "outward"},
        {"statistic": "point"},
        {"values": [[1, 2]]},
        {"values": [[1, 2], [np.nan, 2]]},
        {"values": [[1, True], [0, 2]]},
        {"values": np.ma.array([[1, 2], [3, 4]], mask=True)},
        {"faces": ("n", "n")},
        {"faces": ("n", " ")},
        {"reference_C": -274},
        {"edges_s": [0, 3, 3]},
    ],
)
def test_reject_change(change):
    with pytest.raises(ValueError):
        replace(sample(), **change)
