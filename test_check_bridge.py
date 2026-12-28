"""Small, offline checks for the fixed 384-pixel downstream placement gate."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_bridge as cb
from restore import sha, verified_manifest


class TestGate(unittest.TestCase):
    def test_population(self):
        rows = cb.keys()
        self.assertEqual(set(rows), set(verified_manifest()))
        self.assertEqual(sum(r["place"] is None for r in rows.values()), 1)
        self.assertEqual(sum(r["mesh_bytes"] + r["bytes"] for r in rows.values()), 6_774_011)
        self.assertEqual(sum(r["starts"] for r in rows.values()), 43_883)
        self.assertEqual(rows["20260225160055"]["best"], 468)

    def test_complete_even_with_boundary_holes(self):
        mask = np.ones((5, 6), bool)
        mask[0, 0] = mask[-1, -2] = False
        for n in (1, 2, 3, 4):
            expected = [[y, x] for y in range(6-n) for x in range(7-n)
                        if mask[y:y+n, x:x+n].all()]
            self.assertEqual(cb.complete(mask, n).tolist(), expected)
        self.assertEqual(len(cb.complete(mask, 5)), 0)

    def test_strict_pixel_and_inclusive_area(self):
        self.assertEqual(cb.MIN_ACTIVE, 7373)
        v = np.full((384, 385), 127, np.uint8)
        v[:19, :384] = 128
        v[19, :76] = 255
        coords = np.array([[0, 0], [0, 1]])
        self.assertEqual(cb.activity(v, coords)[0], 7372)
        v[19, 76] = 128
        self.assertEqual(cb.activity(v, coords).tolist(), [7373, 7353])
        with self.assertRaises(ValueError):
            cb.activity(v, np.array([[1, 0]]))

    def test_single_whole_window(self):
        grid = np.zeros((22, 23), bool)
        grid[1:, 2:] = True
        key = np.zeros((440, 460), np.uint8)
        key[20:40, 40:424] = 128
        a = cb.gate("demo", grid, key, [.195]*2, [.05]*2)
        self.assertEqual(a["place"], [20, 40])
        self.assertEqual(a["picked"], 7680)
        self.assertEqual(a["first"], 1)
        for before, after, data in [([.195]*2, [.05, .06], key), ([.195]*2, [.051]*2, key),
                                    ([.195]*2, [.05]*2, key[:-1]), ([.05]*2, [.05]*2, key)]:
            with self.assertRaises(ValueError):
                cb.gate("demo", grid, data, before, after)
        a = cb.gate("demo", grid, key*0, [.195]*2, [.05]*2)
        self.assertIsNone(a["place"])
        self.assertEqual(a["above"], 0)

    def test_200_tries_only(self):
        grid = np.ones((40, 60), bool)
        image = np.zeros((800, 1200), np.uint8)
        class Stub:
            def permutation(self, n):
                return np.arange(n)
        with patch.object(cb.np.random, "default_rng", return_value=Stub()):
            for k, expected in [(200, None), (199, 200)]:
                counts = np.zeros(20*40, np.int32)
                counts[k] = cb.MIN_ACTIVE
                with patch.object(cb, "activity", return_value=counts):
                    result = cb.gate("test", grid, image, [.195]*2, [.05]*2)
                    self.assertEqual(result["first"], expected)
                    self.assertEqual(result["above"], 1)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            with self.assertRaises(FileNotFoundError):
                cb.source(base, "missing", sha(b"a"), False)
            (base / "changed").write_bytes(b"b")
            with patch.object(cb, "get_file", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    cb.source(base, "changed", sha(b"a"), True)
            self.assertEqual((base / "changed").read_bytes(), b"b")


if __name__ == "__main__":
    unittest.main()
