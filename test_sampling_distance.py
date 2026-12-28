from pathlib import Path
import json
import unittest

import numpy as np

from sampling_distance import compare, neighborhood


class SampleGroups(unittest.TestCase):
    def test_strict_inner_and_closed_outer_endpoints(self):
        points = [[1, 1], [1.1249, 1], [1.125, 1], [1.25, 1.25],
                  [1.25, .751], [1, 1.26], [.65, 1.35], [2, 1], [3.4, 1.4]]
        reduce = neighborhood(points, (4, 3), .125, .25)
        got = reduce([2, 4, 100, 8, 100, 100, 4, 100, 100])
        np.testing.assert_array_equal(got, [[3, 6]])

    def test_rectangular_and_equal_group_weight(self):
        p = [[0, 3], [.35, 3.35], [.32, 3.35], [1, 0], [.65, .35]]
        a = neighborhood(p, (2, 4), .125, .25)([8, 2, 6, 9, 2])
        np.testing.assert_array_equal(a, [[8, 4], [9, 2]])
        self.assertEqual(a[:, 1].mean(), 3)

    def test_refuse_groups_with_no_paired_samples(self):
        for points in ([[0, 0], [1.3, 1.3]], [[-1, 1]], [[float("nan"), 1]], [[.3]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                neighborhood(points, (2, 2), .125, .25)

    def test_validate_shape_values_and_distance(self):
        p = [[0, 0], [.3, .3]]
        for x, y in ((0, .3), (.2, .2), (.15, .55)):
            with self.assertRaises(ValueError):
                neighborhood(p, (2, 2), x, y)
        for values in ([1], [1, np.inf]):
            with self.assertRaises(ValueError):
                neighborhood(p, (2, 2), .125, .25)(values)

    def test_reproduce_comparisons(self):
        path = Path(__file__).parent / "evidence" / "sampling-distance.json"
        expected = json.loads(path.read_bytes())
        replay = compare()
        self.assertEqual(replay["source"], expected["source"])
        self.assertEqual(set(replay["primary_by_segment"]), set(expected["primary_by_segment"]))
        for row, ref in zip(replay["estimates"], expected["estimates"], strict=True):
            for key, vals in row["summary"].items():
                saved = ref["summary"][key]
                for field in ("near", "far"):
                    self.assertAlmostEqual(vals[field], saved[field], places=9)
                for field in ("groups", "worse_far"):
                    self.assertEqual(vals[field], saved[field])
        cubic = replay["estimates"][0]["summary"]["cubic"]
        self.assertEqual((cubic["groups"], cubic["worse_far"]), (54722, 53831))
