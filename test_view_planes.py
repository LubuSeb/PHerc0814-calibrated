import base64
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import view_planes as view


class MarchLayers(unittest.TestCase):
    def setUp(self):
        self.ct = np.ones((109, 99, 99), np.uint8)

    def test_reverse_mapping(self):
        # Original March centers lie at (index + 0.5) / 20 in mesh units.
        for sid, start, pixel, gap in [
                ("20260225160055", [7040, 5376], [1853, 1426], 4.44349402545),
                ("20260226123353", [3072, 2176], [836, 606], 3.67377789046)]:
            with patch.object(view, "historical", return_value=self.ct) as get:
                _, first, indices, delta = view.historical_ct(sid, start, Path("."), False)
            self.assertFalse(get.call_args.args[2])
            self.assertEqual([a + b[192] for a, b in zip(first, indices)], pixel)
            self.assertAlmostEqual(np.hypot(*np.asarray(delta)[:, 192]), gap, places=6)
            self.assertTrue((np.abs(delta) <= 4.681).all())
            self.assertEqual(get.call_args.args[0]["old_ranges"],
                             [[p-49, p+50] for p in pixel])

    def test_empty_column(self):
        self.ct[:, 33, 18] = 0
        with patch.object(view, "historical", return_value=self.ct), self.assertRaisesRegex(
                ValueError, "empty CT column"):
            view.historical_ct("20260225160055", [7040, 5376], Path("."), False)

    def test_remote_center(self):
        sid = "20260225160055"
        axes = view.axes(sid)
        axes[0]["knot"][7042] += 0.1
        with patch.object(view, "axes", return_value=axes), patch.object(
                view, "historical", return_value=self.ct), self.assertRaisesRegex(ValueError, "nearest"):
            view.historical_ct(sid, [7040, 5376], Path("."), False)

    def test_signed_sequence(self):
        self.ct[:, 12, 14] = np.arange(109)
        result = view.array_data(self.ct)
        self.assertEqual(result["shape"], [109, 99, 99])
        blob = base64.b64decode(result["data"], validate=True)
        self.assertEqual(hashlib.sha256(blob).hexdigest(), result["sha256"])
        self.assertEqual(blob[12*99+14::99*99], bytes(range(109)))
        for bad in (self.ct.astype("i2"), self.ct[1:]):
            with self.assertRaises(ValueError):
                view.array_data(bad)

    def test_metadata(self):
        with tempfile.TemporaryDirectory() as work:
            page = Path(work) / "view.html"
            with self.assertRaisesRegex(ValueError, "metadata"):
                view.write(dict(segment="<"), page)
            self.assertFalse(page.exists())


if __name__ == "__main__":
    unittest.main()
