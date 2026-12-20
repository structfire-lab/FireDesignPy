"""Use closed forms and independent integration on the thermal mesh."""

import csv
import json
import unittest

import numpy as np

from examples.beam.__main__ import files
from examples.beam.ambient import (
    AREA,
    COLD_UY,
    HEIGHT,
    INERTIA,
    LOAD,
    SPAN,
    WEB,
    WIDTH,
    E,
)
from examples.beam.model import ALPHA, response, section, section_mesh, thermal_steps


class Beam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = files()
        cls.data = json.loads(cls.output["beam.json"])
        cls.samples = cls.data["samples"]

    def test_cold(self):
        for row in (
            self.data["sdpy_ambient"],
            self.samples[0]["roller"],
            self.samples[0]["restrained"],
        ):
            self.assertAlmostEqual(row["mid_uy_m"], COLD_UY, delta=1e-12)
            for key in ("left_y_N", "right_y_N"):
                self.assertAlmostEqual(row[key], LOAD / 2, delta=1e-7)

    def test_uniform_and_linear_temperature(self):
        mesh = section_mesh()
        self.assertAlmostEqual(sum(mesh.tri_area_m2), AREA, delta=1e-14)
        # Full exposed perimeter less the upper flange's external horizontal face.
        self.assertAlmostEqual(
            sum(mesh.edge_length_m), 3 * WIDTH + 2 * HEIGHT - 2 * WEB
        )
        self.assertFalse(
            np.any(
                (mesh.node_loc_xy_m[mesh.boundary_edge_nodes, 1] == HEIGHT / 2).all(
                    axis=1
                )
            )
        )
        for gradient in (0, -100, 100):
            temp = 50 + gradient * mesh.node_loc_xy_m[:, 1]
            fibers = section(mesh, temp)
            for restrained in (True, False):
                r = response(fibers, restrained)
                self.assertAlmostEqual(
                    r["mid_uy_m"], COLD_UY + ALPHA * gradient * SPAN**2 / 8, delta=1e-12
                )
                self.assertAlmostEqual(
                    r["axial_N"],
                    -E * AREA * ALPHA * 30 if restrained else 0,
                    delta=1e-6,
                )

    def test_integrate_nodal_fields(self):
        mesh = section_mesh()
        area = mesh.tri_area_m2
        y = mesh.node_loc_xy_m[mesh.tri_nodes, 1]
        for (time, values), sample in zip(
            thermal_steps(mesh), self.samples, strict=True
        ):
            self.assertEqual(time, sample["time_s"])
            dt = values[mesh.tri_nodes] - 20
            integral = area @ dt.mean(axis=1)
            # Integral of linear shape functions Ni*Nj is A*(1+delta_ij)/12.
            first = area @ (y.sum(axis=1) * dt.sum(axis=1) + (y * dt).sum(axis=1)) / 12
            for label in ("roller", "restrained"):
                r = sample[label]
                force = -E * ALPHA * integral if label == "restrained" else 0
                extension = (
                    0 if label == "restrained" else SPAN * ALPHA * integral / AREA
                )
                self.assertAlmostEqual(r["right_ux_m"], extension, delta=1e-12)
                self.assertAlmostEqual(
                    r["mid_uy_m"],
                    COLD_UY + ALPHA * first * SPAN**2 / (8 * INERTIA),
                    delta=1e-12,
                )
                for v in (r["axial_N"], -r["left_x_N"], r["right_x_N"]):
                    self.assertAlmostEqual(v, force, delta=1e-6)
                for key in ("left_y_N", "right_y_N"):
                    self.assertAlmostEqual(r[key], LOAD / 2, delta=1e-6)

    def test_output(self):
        self.assertEqual([s["time_s"] for s in self.samples], list(range(0, 121, 5)))
        self.assertNotIn(b"__BEAM__", self.output["beam.html"])
        self.assertIn(self.output["beam.json"], self.output["beam.html"])
        table = list(csv.DictReader(self.output["history.csv"].decode().splitlines()))
        self.assertEqual(len(table), 50)
        for row in table:
            sample = self.samples[int(row["time_s"]) // 5]
            for key, v in sample[row["support"]].items():
                self.assertEqual(float(row[key]), v)
        self.assertGreater(
            self.samples[-1]["bottom_center_C"], self.samples[-1]["top_center_C"]
        )
        self.assertLess(self.samples[-1]["roller"]["mid_uy_m"], COLD_UY)
