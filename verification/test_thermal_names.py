"""Both import paths must use the same element kernel."""
import numpy as np
from firethermalpy.section import ThermalSolver
from firethermalpy.section.elements.t3 import t3_geometry
from firethermalpy.section.elements.tri3 import tri3_geometry
from firethermalpy.tri3 import ThermalSolver as LegacySolver


def test_thermal_names():
    assert t3_geometry is tri3_geometry and ThermalSolver is LegacySolver
    xy = np.array([[0., 0.], [2., 0.], [0., 1.]])
    area, g = t3_geometry(xy, np.array([[0, 1, 2], [0, 2, 1]]))
    np.testing.assert_allclose(area, [1., 1.])
    np.testing.assert_allclose(g[0], [[1.25, -.25, -1.], [-.25, .25, 0.], [-1., 0., 1.]])
    np.testing.assert_allclose(g[1], g[0][[0, 2, 1]][:, [0, 2, 1]])
