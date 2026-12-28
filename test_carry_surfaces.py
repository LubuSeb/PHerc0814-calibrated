"""Small TIFXYZ fixtures for the file-based Scan-bridge export."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import tifffile

import carry_surfaces as carry
import replay_bridge as replay


class ExportCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / carry.name("20260225160055", carry.DECEMBER)
        self.path.mkdir()
        self.matrix = np.column_stack([np.eye(3), np.array([3., 1., -8.])])
        self.inverse = np.column_stack([np.eye(3), -self.matrix[:, 3]])
        self.points = np.array([[[1., 2., 12.], [-1., -1., -1.]], [[8., 4., 10.], [1., 10., 9.]]])
        self.live = (self.points >= 0).all(-1)
        self.before = dict(scale=[.05, .05], uuid="source", bbox=[[0,0,0], [20,20,20]])
        self.meta = {**self.before, "uuid": self.path.stem,
                     "bbox": [[1.,2.,9.], [8.,10.,12.]],
                     "carried": dict(from_volume="aug", to_volume="dec", matrix=self.inverse.tolist())}
        self.old = self.points.copy()
        self.old[self.live] += self.matrix[:, 3]
        self.write()

    def write(self):
        (self.path/"meta.json").write_text(json.dumps(self.meta), encoding="utf-8")
        for i,k in enumerate("xyz"):
            tifffile.imwrite(self.path/(k+".tif"), self.points[...,i].astype("f4"))

    def check(self):
        before = (self.old, self.live, self.before)
        return carry.inspect(self.path, before, self.matrix, "aug", "dec")

    def test_exact(self):
        result = self.check()
        self.assertEqual((result["live"], result["max_roundtrip_voxels"]), (3, 0))

    def test_wrong_volume(self):
        self.meta["carried"]["from_volume"] = "march"
        self.write()
        with self.assertRaisesRegex(ValueError, "direction"):
            self.check()

    def test_gap_and_changed_coordinate(self):
        self.points[1, 0, 0] += .125
        self.write()
        with self.assertRaisesRegex(ValueError, "positions"):
            self.check()
        self.points[0, 1, :] = 4
        self.write()
        with self.assertRaisesRegex(ValueError, "support"):
            self.check()

    def test_wrong_scale_and_unexpected_file(self):
        self.meta["scale"] = [.195, .195]
        self.write()
        with self.assertRaisesRegex(ValueError, "scale"):
            self.check()
        (self.path/"mask.tif").touch()
        with self.assertRaisesRegex(ValueError, "four-file"):
            self.check()

    def test_reopened_mismatch_precedes_sampling(self):
        tf = SimpleNamespace(points=lambda p: p, source="aug", target="dec")
        fake = SimpleNamespace(read_surface=lambda path: (self.points, self.meta))
        with self.assertRaisesRegex(ValueError, "Wrong December"):
            replay.reopened_check(fake, None, None, tf, self.old, 20, (0,0), self.path, None)


if __name__ == "__main__":
    unittest.main()
