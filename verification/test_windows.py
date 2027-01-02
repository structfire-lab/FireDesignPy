import math
import unittest

from firedesign.response import Status, crossing, index, paired, scores


class ComparisonTests(unittest.TestCase):
    def test_reject_duplicates(self):
        with self.assertRaises(ValueError):
            index([(1, 1), (1, 2)])

    def test_nonfinite(self):
        for x in (math.inf, math.nan, -math.inf):
            with self.assertRaises(ValueError):
                index([(1, x)])

    def test_time_intersection(self):
        self.assertEqual(
            paired({0: 0, 1: 0, 3: 0}, [{1: 5, 2: 2, 3: 6}, {0: 3, 1: 4, 4: 2}]), [1]
        )

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            paired({0: 0, 1: 1}, [{0: 0, 2: 2}])

    def test_downward_sign(self):
        s = scores("X", "Y", {1: -3, 2: -8}, {1: -5, 2: -7}, [1, 2])
        self.assertEqual((s["mae_mm"], s["bias_mm"]), (1.5, -0.5))

    def test_no_false_event(self):
        self.assertEqual(
            crossing({10: -1, 20: -2}, 3, completed=True).status, Status.NOT_REACHED
        )

    def test_first_bracket(self):
        event = crossing({1: -1, 2: -3, 3: -2, 4: -4}, 2, completed=True)
        self.assertEqual(
            (event.status, event.bracket_s, event.time_s), (Status.REACHED, (1, 2), 1.5)
        )

    def test_upper_bound(self):
        for y in (-2, -3):
            event = crossing({10: y, 20: -4}, 2, completed=True)
            self.assertEqual(event.status, Status.ALREADY_AT_LIMIT)
            self.assertEqual(event.bracket_s, (10, 10))
            self.assertIsNone(event.time_s)

    def test_stop(self):
        for series in ({}, {0: 0, 2: -1}):
            self.assertEqual(
                crossing(series, 2, completed=False).status, Status.INTERRUPTED
            )
        self.assertEqual(crossing({0: 0, 10: -2}, 2, completed=False).time_s, 10)

    def test_invalid_input(self):
        for limit in (0, -1, True, math.inf, math.nan):
            with self.assertRaises(ValueError):
                crossing({1: 0, 2: -4}, limit, completed=True)
        for series in ({}, {-1: 0}, {10: -3, 20: math.nan}):
            with self.assertRaises(ValueError):
                crossing(series, 2, completed=True)

    def test_incomplete_pair(self):
        with self.assertRaises(KeyError):
            scores("X", "Y", {1: -3, 2: -8}, {1: -5}, [1, 2])

    def test_no_overlap_in_result(self):
        with self.assertRaises(ValueError):
            scores("X", "Y", {1: -3}, {1: -5}, [1, 1])


if __name__ == "__main__":
    unittest.main()
