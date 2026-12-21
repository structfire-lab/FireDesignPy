"""Synthetic storage checks for an installed FireDesignPy distribution."""

import unittest

import numpy as np
from firethermalpy import MaterialTable, RobinRadiation, ThermalMesh, ThermalSolver


class TabulatedStorage(unittest.TestCase):
    def test_stationary_and_crossing(self):
        table = MaterialTable([0, 1, 2], [1] * 3, [7, 9, 11], [0, 2, 7])
        # Right derivative at the interior knot. The last knot uses the left.
        for t, expected in ((0, 2), (1, 5), (2, 5)):
            self.assertEqual(table.trial_secant_capacity(t, t), expected)
        h = 2.0**-32
        a, b = 1 - 3 * h, 1 + h
        for old, new in ((a, b), (b, a)):
            self.assertEqual(table.trial_secant_capacity(old, new), (3 * 2 + 5) / 4)

    def test_generated_enthalpy(self):
        table = MaterialTable([0, 1, 2], [1] * 3, [2, 6, 10])
        self.assertEqual(table.trial_secant_capacity(0.25, 0.25), 4)
        self.assertEqual(table.trial_secant_capacity(1, 1), 8)

    def test_uniform_storage_is_independent_of_datum(self):
        # A = 0.5 m². Both faces of the energy balance use J/m.
        mesh = ThermalMesh(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            np.array([[0, 1, 2]]),
            np.array([0]),
            np.array([[0, 1], [1, 2], [2, 0]]),
        )
        h = 2.0**-31
        for datum in (0.0, 2.0**40):
            table = MaterialTable(
                [0.0, 1.0], [1.0, 1.0], [5.0, 5.0], [datum, datum + 4.0]
            )
            for start, stop in ((0.5, 0.5 + h), (0.5 + h, 0.5)):
                bc = RobinRadiation(lambda _, v=stop: v, lambda _, v=stop: v, 10.0, 0.7)
                r, info = ThermalSolver(mesh, {0: table}, bc).residual(
                    np.full(3, start), np.full(3, stop), 0.25, 1.0
                )
                expected = 0.5 * 4 * (stop - start)
                self.assertAlmostEqual(info["storage_J_m"], expected, delta=1.0e-15)
                self.assertAlmostEqual(0.25 * r.sum(), expected, delta=1.0e-15)
