"""Offline input drawing examples. Run with unittest discovery."""

import json
import unittest
from pathlib import Path

from structfire_view_basic.drawing import draw

EX = Path(__file__).resolve().parents[1] / "examples"


def sample(name="heated", **changes):
    obj = json.loads((EX / f"{name}.json").read_bytes())
    return json.dumps({**obj, **changes}).encode()


class DrawingTests(unittest.TestCase):
    def test_product_marks(self):
        header = draw(sample("heated"))[0].split("</header>", 1)[0]
        self.assertIn('data-viewer="fdpy"', header)
        self.assertEqual(header.count("<svg "), 1)

    def test_other_product(self):
        with self.assertRaises(ValueError):
            draw(sample(profile="sdpy"))
        with self.assertRaises(ValueError):
            draw(sample(results=[1, 2]))

    def test_heated(self):
        data = sample("heated")
        html, n = draw(data)
        self.assertEqual(n, 0)
        self.assertEqual(html.count("data-face="), 11)
        self.assertNotIn('data-face="top"', html)
        self.assertIn("120 s", html)
        hot = sample("heated", heat=["left", "right", "bottom", "recess", "top"])
        self.assertEqual(draw(hot)[0].count("data-face="), 12)

    def test_bad_input(self):
        for data in (
            b"[]",
            b"{",
            b'{"profile":true}',
            b'{"a":1,"a":2}',
            b'{"x":NaN}',
            b" " * 32769,
            sample(other="ignored"),
        ):
            with self.subTest(data=data[:12]), self.assertRaises(ValueError):
                draw(data)

    def test_location(self):
        for name, key, bad, group in [
            ("heated", "web", "10 mm", "section"),
            ("heated", "heat", ["left", True], "section"),
            ("heated", "step", "0 s", "fire"),
            ("heated", "output_interval", "7 s", "fire"),
            ("heated", "direction", "zero", "load"),
        ]:
            with self.subTest(field=key):
                html, n = draw(sample(name, **{key: bad}))
                self.assertGreater(n, 0)
                self.assertIn(f'href="#{group}"', html)
                self.assertIn(f"/{key}</code>", html)
                self.assertNotIn("<script", html)
                if group in ("load", "span"):
                    self.assertNotIn("data-force=", html)
