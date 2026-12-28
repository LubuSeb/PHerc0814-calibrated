"""Verify address recovery and reject edited or ambiguous saved geometry."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from find_point import locate
import review_pin as pin


class SavedLocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = np.full((176,210,3),500.,np.float32)
        cls.mesh[43,106,2] += 16.
        cls.row = locate("20260225160055","archive",[840,2100],estimate=False)
        cls.doc = pin.document(cls.row,cls.mesh)

    def verify(self,doc):
        raw = copy.deepcopy(doc)
        with patch.object(pin,"grid_at",return_value=self.mesh):
            row = pin.recover(doc,None,estimate=False)
        self.assertEqual(raw,doc)
        return row

    def test_bookmark_and_native_export(self):
        for native in [False,True]:
            with self.subTest(native=native):
                doc = copy.deepcopy(self.doc)
                item = doc["collections"]["1"]
                if native:
                    item["windings_linked"] = []
                    item["points"]["1"]["links"] = []
                recovered = self.verify(doc)
                self.assertEqual(recovered.pop("verified_point")["xyz"],[500.,500.,500.01])
                self.assertEqual(recovered,self.row)
                self.assertAlmostEqual(pin.projection(self.mesh,recovered)["same_uv_triangle_distance_voxels"],.01)

    def test_near_limit_is_a_warning(self):
        row = dict(input_grid="archive",archive_yx=[849,2109])
        self.assertTrue(pin.projection(self.mesh,row)["near_link_limit"])

    def test_fresh_not_resnapped(self):
        p = locate("20260226123353","fresh",[4043,2153],estimate=False)
        row = self.verify(pin.document(p,self.mesh))
        self.assertEqual(row["fresh_yx"],[4043,2153])
        self.assertEqual(row["input_grid"],"fresh")

    def test_modified_bookmark(self):
        for path,value in [
            ("tags/row","841"),("tags/column","2099"),("tags/segment","20260226123353"),
            ("tags/volume_uuid","other"),("tags/grid","fresh"),("tags/grid","preview"),
            ("tags/row",None),("tags/column","02100"),("uuid","other"),("points/2",{}),
            ("coordinates/volume_uuid","other"),("coordinates/scale_factor",True),
            ("name","renamed"),("points/1/p",[500.,500.,500.010000000001]),
            ("points/1/links",[1]),("windings_linked",[]),("origin","other"),
            ("color",[True,.63,.1])]:
            doc = copy.deepcopy(self.doc)
            item = doc["collections"]["1"]
            *parents,key = path.split("/")
            for name in parents:
                item = item[name]
            item[key] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                self.verify(doc)

    def test_malformed(self):
        for doc in (None,[],{},{"collections":{"1":None}},{"collections":{}},
                    {**self.doc,"collections":{"1":self.doc["collections"]["1"],"2":{}}}):
            with self.assertRaises(ValueError):
                self.verify(doc)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.json"
            path.write_text('{"collections":{},"collections":{}}')
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                pin.read(path)


if __name__=="__main__":
    unittest.main()
