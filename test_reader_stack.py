"""Verify the reader adapter without requiring a native build or large downloads."""
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import numpy as np

from reader_stack import read, releases


class TestMountedDepth(unittest.TestCase):
    def setUp(self):
        self.items = releases()
        self.tag = next(t for t in self.items if "20260225160055-" in t and "-depth109-" in t)
        self.view = MagicMock()
        self.lookup = self.view.surface_volumes.zarr
        self.source = self.lookup.return_value.source
        self.source.axes = ("z","y","x")
        self.reader = self.source.open.return_value.__enter__.return_value
        self.reader.shape = self.items[self.tag][0]["shape_zyx"]
        self.data = np.arange(109*6,dtype="u1").reshape(109,2,3)
        self.reader.__getitem__.return_value = self.data

    def test_terminal_crop(self):
        _,h,w = self.reader.shape
        data = read(self.view,self.tag,(h-2,w-3),(2,3))
        self.lookup.assert_called_once_with(id=self.tag)
        self.reader.__getitem__.assert_called_once_with(
            (slice(None),slice(h-2,h),slice(w-3,w)))
        self.data[:] = 0
        self.assertEqual(int(data[0,1,2]),5)

    def test_explicit_id_and_coordinates(self):
        for t in ["",None,"catalog:123",self.tag[:-1],"user:pherc0814-fake"]:
            with self.assertRaises(ValueError):
                read(self.view,t,(0,0),(2,3))
        self.lookup.assert_not_called()
        for start,size in [((-1,0),(2,3)),((0,0),(0,3)),((0,0),(True,1)),((0.,2),(1,3)),
                           ((0,0),(2,)),((9989,9911),(2,3)),(None,(2,3))]:
            with self.assertRaises(ValueError):
                read(self.view,self.tag,start,size)
        self.reader.__getitem__.assert_not_called()

    def test_zarr_level_and_phase(self):
        for shape in [(28,9990,9912),(109,4995,4956),(9990,9912,109)]:
            self.reader.shape = shape
            with self.assertRaisesRegex(ValueError,"size or phase"):
                read(self.view,self.tag,(0,0),(2,3))
        self.source.axes = ("x","y","z")
        with self.assertRaisesRegex(ValueError,"ZYX"):
            read(self.view,self.tag,(0,0),(2,3))
        self.reader.__getitem__.assert_not_called()

    def test_short_or_wrong_format(self):
        for arr in [self.data[:28],self.data.astype("u2"),self.data[:,:1]]:
            self.reader.__getitem__.return_value = arr
            with self.assertRaisesRegex(ValueError,"Unexpected crop"):
                read(self.view,self.tag,(0,0),(2,3))

    def test_inventory_and_native_receipt(self):
        self.assertEqual(len(self.items),18)
        for tag,(e,volume) in self.items.items():
            n,h,w = e["shape_zyx"]
            self.assertIn(f"-{volume}-depth{n}-",tag)
            y,x = e["sample_yx"]
            self.assertTrue(64<=y<=h-64 and 64<=x<=w-64)
            self.assertTrue((y-64)%128 or (x-64)%128)
        results = json.loads((Path(__file__).parent/"evidence/mounted-depth.json").read_bytes())
        self.assertTrue(results["round_trip"])
        self.assertEqual({q["shape"][0] for q in results["reads"]},{109,28,29})
        for row in results["reads"]:
            e,volume = self.items[row["id"]]
            self.assertEqual(row["volume"],volume)
            self.assertEqual(row["digest"],e["crop_uint8_zyx_sha256"])
            self.assertEqual(row["yx"],[v-64 for v in e["sample_yx"]])
            self.assertTrue(row["ambiguous"] and row["id"] in row["choices"])
            self.assertEqual(row["chunks"],4)
        self.assertEqual(len(results["probes"]),18)
        self.assertEqual(len(results["refusals"]),30)


if __name__=="__main__":
    unittest.main()
