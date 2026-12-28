"""Check both directions at actual March pins and guard the full-grid contract."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import find_point as point

A = "20260225160055"
B = "20260226123353"


class MarchAddresses(unittest.TestCase):
    def test_six_full_canvases(self):
        old = restored = 0
        for sid in sorted(point.verified_manifest()):
            occupied,cells = point.domain(sid)
            h,w = point.reference(sid)["shape"]
            coarse = cells.repeat(20,0).repeat(20,1)
            self.assertTrue(np.all(~occupied | coarse))
            old += int(occupied.sum())
            restored += int(coarse.sum())
            for axis,n,m,content in zip(point.axes(sid),occupied.shape,(h,w),
                                        [cells.any(axis=1),cells.any(axis=0)],strict=True):
                # The reverse partitions cover [0,m). Even on the first
                # active knot, a centered 128 x 128 crop fits.
                bounds = axis["limits"]
                self.assertEqual((bounds[0],bounds[-1]),(0,m))
                self.assertEqual(set(np.diff(bounds)),{3,4})
                self.assertTrue((abs(axis["fractional"]-axis["nearest"])<=.5).all())
                archive = np.repeat(np.arange(n),np.diff(bounds))
                self.assertTrue(np.array_equal(archive,axis["original"]))
                self.assertTrue(np.array_equal(archive[axis["nearest"]],np.arange(n)))
                live = np.flatnonzero(content[archive//20])
                self.assertGreaterEqual(live[0],64)
                self.assertLessEqual(live[-1]+64,m)
        self.assertEqual((old,restored-old),(29334200,435400))

    def test_forward_pin(self):
        p = point.locate(A,"archive",[840,2100])
        self.assertTrue(p["input_supported"])
        self.assertEqual(p["fresh_yx"],[3279,8196])
        self.assertEqual(p["fresh_footprint_half_open"],[[3278,8195],[3282,8199]])
        self.assertEqual(p["scan_blocks_mib"],42)
        self.assertEqual(p["chart"],"Chart-"+A+".html#3279,8196")
        self.assertAlmostEqual(p["nominal_separation_um"],1.47655,4)

    def test_keep_input_in_reverse(self):
        p = point.locate(B,"fresh",[4213,1791])
        self.assertEqual(p["archive_yx"],[1079,459])
        self.assertEqual(p["archive_to_fresh_yx"],[4212,1793])
        self.assertEqual(p["fresh_yx"],[4213,1791])
        self.assertEqual(p["start_yx"],[4149,1727])
        self.assertEqual(p["calibrated_august_t2_nearest_yx"],p["archive_yx"])
        self.assertTrue(p["chart"].endswith("#4213,1791"))

    def test_unsupported_old_signal(self):
        p = point.locate(A,"archive",[1270,200])
        self.assertTrue(p["projected"])
        self.assertFalse(p["archived_signal"] or p["input_supported"])
        self.assertIn("4957 782 --grid fresh",p["note"])
        self.assertEqual(p["fresh_yx"],[4957,782])
        with mock.patch.object(point.render_patch,"replay") as render:
            with self.assertRaisesRegex(ValueError,"unsupported"):
                point.replay(p,None)
            render.assert_not_called()
        p = point.locate(A,"fresh",p["fresh_yx"])
        self.assertTrue(p["input_supported"])
        self.assertFalse(p["archived_signal"])
        self.assertEqual(p["scan_blocks_mib"],32)

    def test_padding_and_axis_order(self):
        p = point.locate(A,"fresh",[0,0])
        self.assertFalse(p["projected"] or p["input_supported"])
        self.assertNotIn("chart",p)
        self.assertIsNone(p["calibrated_august_t2_nearest_yx"])
        q = point.locate(A,"fresh",[2177,7336])
        self.assertIsNone(q["calibrated_august_t2_nearest_yx"])
        self.assertEqual(q["archive_yx"],[558,1880])
        self.assertNotIn("start_yx",p)
        for g,v in (("fresh",[-1,0]),("fresh",[0,9912]),("archive",[2560,0]),
                    ("archive",[0,2540]),("archive",[0,True]),("archive",[1.,0]),
                    ("preview",[1,0]),("fresh",[1,1,1])):
            with self.assertRaises(ValueError):
                point.locate(A,g,v)

    def test_wrong_prediction_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"copied.tif"
            path.write_bytes(b"preview or another scan")
            with self.assertRaisesRegex(ValueError,"original full-size"):
                point.check_map(path,A)
            asset = {"bytes":path.stat().st_size,"sha256":"0"*64}
            seg = {"assets":{"march_prediction":asset}}
            with mock.patch.object(point,"manifest",return_value={"segments":{A:seg}}):
                with self.assertRaisesRegex(ValueError,"prediction file"):
                    point.check_map(path,A)


if __name__=="__main__":
    unittest.main()
