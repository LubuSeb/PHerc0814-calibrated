"""Offline export checks using the same synthetic signals as test_maps."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import tifffile

import test_maps
from assemble import save_image
from canonical import file_hash
from export_map import export
from read_map import read_bundle
from windows import MASKS, Source


class PortableTest(unittest.TestCase):
    def setUp(self):
        fixture = test_maps.MapTest("test_valid_zero")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.m = fixture
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.dest = Path(root.name) / "bundle"
        self.s = fixture.f.root / "sensitivity"
        self.s.mkdir()
        seg = fixture.plan.segment
        p = tifffile.imread(fixture.maps / "strict.tif")
        rec = dict(registration_sha256=file_hash(fixture.reg), mask_sha256=MASKS[seg],
                   segment=seg, shape_yx=fixture.doc["shape_yx"], origin_yx=fixture.doc["origin_yx"],
                   example=True, slab=[-31, 30], windows=[], counts={"retained": int((p > 0).sum())},
                   mask=save_image(self.s / "conservative.tif", p))
        (self.s / "sensitivity.json").write_text(json.dumps(rec))
        self.pin = json.loads(Path(__file__).with_name(seg + "-inputs.json").read_bytes())["example"]

    def emit(self):
        # The synthetic fixture deliberately has a different input digest.
        with mock.patch.object(Source, "input_key", return_value=self.pin):
            export(self.m.maps, self.s, self.m.f.root, self.m.f.proof, self.dest)

    def test_require_the_real_stack(self):
        with self.assertRaisesRegex(ValueError, "62 input planes"):
            export(self.m.maps, self.s, self.m.f.root, self.m.f.proof, self.dest)
        self.assertFalse(self.dest.exists())

    def test_relocation_and_mask(self):
        self.emit()
        with self.assertRaisesRegex(ValueError, "fresh output"):
            self.emit()
        other = self.dest.rename(self.dest.with_name("moved folder"))
        for start, size in [((0, 0), (384, 384)), ((131, 133), (89, 71)), ((29, 68), (30, 66))]:
            wanted = self.m.crop(start, size, sensitivity=self.s)
            actual = read_bundle(other, start, size)
            self.assertEqual(wanted.keys(), actual.keys())
            for key in actual:
                np.testing.assert_array_equal(actual[key], wanted[key])

    def test_changed_files(self):
        self.emit()
        for name in ("NOTICE.md", "maps/registration.json", "maps/strict.tif", "center.tif",
                     "input-support.tif", "sensitivity/sensitivity.json", "maps/probability.tif",
                     "sensitivity/conservative.tif", "bundle.json", "bundle.sha256"):
            with self.subTest(file=name):
                f = self.dest / name
                blob = f.read_bytes()
                f.write_bytes(blob + b"0")
                with self.assertRaises(ValueError):
                    read_bundle(self.dest)
                f.write_bytes(blob)

    def test_geometry_even_with_a_new_digest(self):
        self.emit()
        p = self.dest / "bundle.json"
        current = json.loads(p.read_bytes())
        for fields in (dict(plane=53), dict(nominal_um=9.362), dict(segment="20260226123353"),
                       dict(inputs="0"*64), dict(example=False), dict(input_planes=[22, 84]),
                       dict(origin_yx=[0, 0]), dict(volume="20260521123630")):
            with self.subTest(modification=fields):
                p.write_text(json.dumps({**current, **fields}))
                (self.dest / "bundle.sha256").write_text(file_hash(p))
                with self.assertRaises(ValueError):
                    read_bundle(self.dest)

    def test_missing_support_cannot_be_a_blank_chunk(self):
        self.emit()
        p = self.dest / "bundle.json"
        current = json.loads(p.read_bytes())
        f = self.dest / "input-support.tif"
        current["files"]["input-support.tif"] = save_image(f, np.zeros((384, 384), dtype="u1"))
        p.write_text(json.dumps(current))
        (self.dest / "bundle.sha256").write_text(file_hash(p))
        with self.assertRaisesRegex(ValueError, "CT center|geometry or CT"):
            read_bundle(self.dest)


if __name__ == "__main__":
    unittest.main()
