"""Check cut forces and end order on synthetic sections."""

import numpy as np
import pytest
from firedesign.model.structural_fire.planar_cuts import project_gauss_resultants


@pytest.mark.parametrize("order", range(2, 9))
def test_linear_projection_and_end_order(order):
    xi, _ = np.polynomial.legendre.leggauss(order)
    moment = 50.0 + 30.0 * xi
    n = 100.0 + 12.0 * xi
    if order >= 3:
        moment += 7.0 * (3 * xi**2 - 1)
    field = project_gauss_resultants(3.0, n, moment)
    reverse = project_gauss_resultants(3.0, n[::-1], -moment[::-1])
    for r in (0.0, 0.2, 1.0):
        a, b = field.at(r), reverse.at(1 - r)
        assert a.axial_N == pytest.approx(100.0)
        assert a.shear_N == pytest.approx(20.0)
        assert a.moment_Nm == pytest.approx(20.0 + 60 * r)
        assert a.moment_Nm == pytest.approx(-b.moment_Nm)
        assert a.shear_N == pytest.approx(b.shear_N)
        assert a.axial_N == pytest.approx(b.axial_N)


def test_bad_requests():
    for length, n, m in [
        (0, [1, 2], [3, 4]),
        (1, [1], [2]),
        (1, [1, 2], [1]),
        (1, [1, 2], [1, np.nan]),
        (True, [1, 2], [3, 4]),
    ]:
        with pytest.raises(ValueError):
            project_gauss_resultants(length, n, m)
    field = project_gauss_resultants(1, [1, 2], [1, 2])
    for r in (-1.0, 1.01, np.inf, True):
        with pytest.raises(ValueError):
            field.at(r)
