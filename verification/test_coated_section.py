"""Temperature regression and simply supported beam diagram checks."""

from pathlib import Path
import re
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_plate_means_and_refinement():
    history = runpy.run_path(str(ROOT / "examples/coated_section.py"))["steel_mean"]
    for coated, end in ((False, 411.39), (True, 120.44)):
        values = history(coated)
        assert values.shape == (120,)
        assert values[-1] == pytest.approx(end, abs=0.005)
        refined = history(coated, divisions=8, dt_s=2.5, steps=240)
        assert abs(refined[-1] - values[-1]) < 0.6


@pytest.mark.parametrize("lang", ["", "ko"])
def test_simply_supported_midpoint_load(lang):
    body = (ROOT / "docs" / lang / "overview.html").read_text(encoding="utf8")
    # SVG S reflects the last control point at midspan.
    path = re.search(r'M13 44C([0-9. ]+)S([0-9. ]+)"', body)
    assert path
    left = np.array([13.0, 44.0, *map(float, path[1].split())]).reshape(4, 2)
    right = np.array(
        [*left[-1], *(2 * left[-1] - left[-2]), *map(float, path[2].split())]
    ).reshape(4, 2)
    np.testing.assert_array_equal(right[-1], [147.0, 44.0])
    t = np.linspace(0, 1, 21)
    basis = np.stack(
        [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3], axis=1
    )
    for x, y in ((basis @ left).T, (basis @ right).T):
        u = np.minimum(x - 13, 147 - x) / 67
        # Normalized Euler-Bernoulli solution, u = distance to nearest end / half-span.
        np.testing.assert_allclose((y - 44) / 24, (3 * u - u**3) / 2, atol=1e-8, rtol=0)
