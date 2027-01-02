"""Single-series checks with no dependency on graphics software."""

import json
import unittest
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree

from structfire_view_basic.plot import BOTTOM, LEFT, RIGHT, TOP, scene, svg
from structfire_view_basic.series import read_series
from structfire_view_basic.web import page

EX = Path(__file__).resolve().parents[1] / "examples"
TEMP = (EX / "temperature.json").read_bytes()


def change(data=TEMP, **fields):
    return json.dumps({**json.loads(data), **fields}).encode()


class SeriesTests(unittest.TestCase):
    def test_kelvin(self):
        s = read_series(
            change(TEMP, unit="K", samples=[[0, 273.15], [1, 0], [2, 373.15]])
        )
        self.assertEqual(
            s.display(False).samples, ((0, 0), (60, Decimal("-273.15")), (120, 100))
        )
        self.assertEqual(
            read_series(TEMP).display(False).samples[9], (720, Decimal("428.6"))
        )

    def test_true_intervals(self):
        s = read_series(change(samples=[[2, 1], [3, 0], [6, -1]]))
        a, b, c = scene(s, "en").findall("circle")
        self.assertEqual(float(b.get("cx")), LEFT + (RIGHT - LEFT) / 4)
        self.assertLess(float(a.get("cy")), float(c.get("cy")))
        self.assertEqual(float(b.get("cy")), (TOP + BOTTOM) / 2)

    def test_constant(self):
        for value in (0, 12, -12):
            with self.subTest(value=value):
                s = read_series(change(samples=[[0, value], [1, value]]))
                points = scene(s, "ko").findall("circle")
                self.assertEqual(points[0].get("cy"), points[1].get("cy"))

    def test_no_script(self):
        s = read_series(TEMP)
        html = page(s, "both", False, False)
        header, main = html.split(b"</header>", 1)
        self.assertIn(b'data-viewer="fdpy"', header)
        self.assertEqual(main.count(b"<svg "), 6)
        self.assertNotIn(b"<script", html)
        self.assertEqual(html.count(b"download="), 6)
        self.assertNotIn(b"image/png", html)
        xml = ElementTree.fromstring(svg(scene(s.display(False), "both")))
        self.assertEqual(len(xml.findall("{*}circle")), len(s.samples))
        self.assertIn("온도", xml.get("aria-label"))

    def test_reject_fields(self):
        for invalid in (
            change(TEMP, component="UX"),
            change(quantity="displacement", component="UX", unit="mm"),
            change(time_unit="hr"),
            change(point="<bad>"),
            change(source="unknown"),
            change(TEMP, samples=[[0, -274], [1, 20]]),
            change(TEMP, unit="K", samples=[[0, -1], [1, 1]]),
            TEMP.replace(b'"point"', b'"point":1,"point"'),
            b"{}",
            b" " * 32769,
        ):
            with self.subTest(case=invalid[:64]), self.assertRaises(ValueError):
                read_series(invalid)

    def test_reject_samples(self):
        for pair in (
            [0, 1],
            [-1, 1],
            [1, False],
            [True, 1],
            [1, None],
            [1, "1"],
            [1],
            [1, 2, 3],
            [1, 1e-20],
            [1, 1e20],
            [1, float("inf")],
            [1, float("nan")],
            None,
        ):
            with (
                self.subTest(row=pair),
                self.assertRaisesRegex(ValueError, "/samples/1"),
            ):
                read_series(change(samples=[[0, 0], pair]))
        for times in ([], [[1, 0]], [[1, 0], [0, 0]], [[k, 0] for k in range(513)]):
            with self.assertRaises(ValueError):
                read_series(change(samples=times))
