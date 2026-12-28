"""Synthetic checks of paired CT texture measures. No archive or network needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import paired_texture as texture


class TextureTest(unittest.TestCase):
    def test_bins(self):
        w = texture.depth_weights()
        self.assertEqual(w.shape, (9, 109))
        np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_array_equal(w, w[::-1, ::-1])
        self.assertEqual(np.flatnonzero(w[4]).tolist(), [52, 53, 54, 55, 56])
        self.assertAlmostEqual(w[4, 54], 2.399 / 9.362)

    def test_shift_direction_and_extent(self):
        stack = np.random.default_rng(42).standard_normal((13, 128, 128))
        for shift in [(0, -1, 0), (2, 3, -3)]:
            moved = np.roll(stack, shift, axis=(0, 1, 2))
            r = texture.compare(stack[2:11], moved, controls=True)
            self.assertEqual(r["full"]["lag_zyx"], list(shift))
            self.assertEqual(r["center_max"]["any244"]["lag_zyx"], list(shift))
            self.assertAlmostEqual(r["full"]["center"], 1)
            self.assertEqual(r["full"]["boundary"], bool(shift[0]))
            if shift[0] == 0:
                self.assertAlmostEqual(r["neighbors"]["up"], 1)

    def test_center_cannot_change_fit(self):
        collar, center = texture.masks()
        self.assertEqual(len(center[0]), 4096)
        self.assertEqual(len(collar[0]), 6528)
        stack = np.random.default_rng(7).standard_normal((13, 128, 128))
        m = texture.highpass(stack[2:11])
        a = texture.highpass(stack)
        baseline = texture.compare(m, a, controls=False)
        self.assertAlmostEqual(baseline["zero"], 1)
        # Flip the entire possible center footprint including all filter margins.
        stack[:, 27:101, 27:101] *= -1
        flipped = texture.compare(m, texture.highpass(stack), controls=False)
        self.assertAlmostEqual(flipped["zero"], -1)
        for key in ("full", "lateral", "depth"):
            self.assertEqual(flipped[key]["collar"], baseline[key]["collar"])
            self.assertEqual(flipped[key]["lag_zyx"], [0, 0, 0])

    def test_bad_inputs(self):
        march = np.ones((109, 128, 128), dtype="u1")
        august = np.ones((29, 128, 128), dtype="u1")
        with self.assertRaises(ValueError):
            texture.prepare(march, august[:28])
        march[:, 64, 64] = 0
        with self.assertRaises(ValueError):
            texture.prepare(march, august)
        with self.assertRaises(ValueError):
            texture.unit(np.ones(5))

    def test_pins_and_archive_selection(self):
        sid = next(iter(texture.TILES))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            marker = path / f"PHerc0814-{sid}-depth29"
            marker.mkdir()
            duplicate = marker.with_suffix(".zip")
            duplicate.touch()
            with self.assertRaisesRegex(ValueError, "Provide one depth29"):
                texture.august_tiles(path, sid)
            for item in (duplicate, marker):
                if item == duplicate:
                    marker.rmdir()
                else:
                    duplicate.unlink()
                    marker.mkdir()
                with patch.object(texture, "crop", return_value={"segment": sid, "mode": "coarse28"}) as call:
                    with self.assertRaisesRegex(ValueError, "phase"):
                        texture.august_tiles(path, sid)
                    self.assertEqual(call.call_args.args[0], item)
            fake = np.zeros((3, 29, 128, 128), "u1")
            np.savez_compressed(path / "tiles.npz", **{s: fake for s in texture.TILES})
            with self.assertRaisesRegex(ValueError, "Wrong August tile"):
                texture.august_tiles(path / "tiles.npz", sid)


if __name__ == "__main__":
    unittest.main()

