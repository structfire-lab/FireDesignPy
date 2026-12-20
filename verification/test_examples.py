"""Run with python -m unittest discover -s verification -v from the repository root."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.materials import evaluate
from examples.protected_tube.__main__ import ROOT, inputs, solve
from examples.protected_tube.run_files import publish, verify
from firedesign.model.thermal_transfer.protected_tube import review_tube


class Examples(unittest.TestCase):
    def test_material_points(self):
        self.assertEqual(evaluate(20)["free_elongation_mm_per_m"], 0)
        hot = evaluate(600)
        self.assertAlmostEqual(hot["steel_yield_MPa"], 355 * 0.47)
        self.assertAlmostEqual(hot["concrete_strength_MPa"], 30 * 0.45)
        self.assertAlmostEqual(hot["steel_conductivity_W_mK"], 54 - 0.0333 * 600)

    def test_review_before_run(self):
        data = inputs(ROOT / "draft.json")
        case = review_tube(**data)
        self.assertEqual(len(case.mesh.c), 738)
        for key, value in (
            ("exposed_faces", ["+z"]),
            ("intent", "solve"),
            ("local_basis", [[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
            ("units", ["mm"]),
            ("script", "extra"),
        ):
            draft = json.loads(data["draft"])
            draft[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                review_tube(**{**data, "draft": json.dumps(draft).encode()})

    def test_plausible_but_foreign_input(self):
        data = inputs(ROOT / "draft.json")
        draft = json.loads(data["draft"])
        draft["section"]["coating_m"] = 0.019
        with self.assertRaisesRegex(ValueError, "RECORD_MISMATCH"):
            review_tube(**{**data, "draft": json.dumps(draft).encode()})
        for key in data["files"]:
            files = dict(data["files"])
            files[key] += b"\n"
            with self.subTest(key=key), self.assertRaises(ValueError):
                review_tube(**{**data, "files": files})

    def test_history_and_projection(self):
        data = inputs(ROOT / "draft.json")
        result = solve(data)
        samples = json.loads(result["history.json"])["samples"]
        transfer = json.loads(result["fibers.json"])
        times = list(range(0, 301, 5))
        self.assertEqual([s["time_s"] for s in samples], times)
        self.assertEqual(transfer["time_s"], times)
        t = np.array([s["temperature_C"] for s in samples])
        np.testing.assert_allclose(t[:, 0], t[:, 1], atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            t[-1], [21.265111, 21.265111, 21.651876], atol=1e-6, rtol=0
        )
        fibers = transfer["fibers"]
        self.assertEqual({f["material"] for f in fibers}, {0})
        self.assertEqual(len({f["id"] for f in fibers}), 210)
        self.assertAlmostEqual(
            sum(f["area_m2"] for f in fibers), (0.24**2 - 0.224**2) / 4
        )
        self.assertEqual(np.shape(transfer["temperature_C"]), (61, 210))
        self.assertLessEqual(transfer["max_mean_error_C"], 1e-10)
        self.assertNotIn(b"__DATA__", result["field.html"])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            pin = publish(out, result)
            self.assertEqual(verify(out, pin), result)
            with self.assertRaises(FileExistsError):
                publish(out, result)
            with self.assertRaises(ValueError):
                verify(out, "0" * 64)
            (out / "history.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                verify(out, pin)
