"""Catalog and portable channel regression checks. No external files required."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np

from check_catalog import compare, manifest
from coordinates import reader


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.ref = manifest()
        self.segments = {}
        for seg,item in self.ref["segments"].items():
            data = []
            for entry in item["assets"].values():
                path = urlsplit(entry["url"]).path.lstrip("/")
                old = entry.get("superseded_by")
                data.append(dict(type=entry["kind"], parameters=deepcopy(entry["parameters"]),
                                 origins=[dict(path=path)],
                                 properties={"superseded_by":{"path":old}} if old else None))
            self.segments[seg] = {"data":data}

    def test_check_snapshots(self):
        self.assertEqual(len(self.segments),6)
        self.assertEqual(sum(self.ref["counts"].values()),68)
        self.assertFalse(compare(self.segments,self.ref))
        self.assertTrue(compare(self.segments,self.ref,True))
        for seg, record in self.segments.items():
            items = record["data"]
            items.reverse()
            self.assertFalse(compare(self.segments,self.ref))
            items.append(items[0])
            self.assertTrue(compare(self.segments,self.ref))
            items.pop()
            superseded = next(x for x in items if x["properties"])
            old = superseded["properties"]
            superseded["properties"] = None
            self.assertTrue(compare(self.segments,self.ref))
            superseded["properties"] = old
        self.segments.pop(seg)
        self.assertTrue(compare(self.segments,self.ref))

    def test_validate_modes(self):
        record = next(iter(self.segments.values()))["data"]
        a = next(e for e in record if e["parameters"].get("transform_revision")=="2")
        del a["parameters"]["transform_revision"]
        self.assertTrue(compare(self.segments,self.ref))
        a["parameters"]["transform_revision"] = "2"
        self.assertFalse(compare(self.segments,self.ref))
        a["origins"].append(dict(path="second"))
        self.assertTrue(compare(self.segments,self.ref))


class PortableReaderTest(unittest.TestCase):
    def setUp(self):
        self.segment = "20260225160055"
        self.crop = dict(segment=np.asarray(self.segment),august_in_grid=np.array([[True,False,True]]),
                         august_nearest_yx=np.array([[[1,0],[-1,-1],[0,2]]]))
        self.data = {(self.segment,d):dict(
            prob=np.array([[0,0,d],[65535,0,0]],"u2"), support=np.full((2,3),255,"u1"))
            for d in [28,29]}

    def test_phases_and_holes(self):
        with patch("coordinates._read_pair",return_value=self.data):
            out = reader(self.crop,maps=["29","28"],restored="restored")
            for phase in [28,29]:
                v = out[f"reader{phase}"]
                self.assertEqual(v[0,0],1.)
                self.assertTrue(np.isnan(v[0,1]))
                self.assertEqual(v[0,2],np.float32(phase/65535))
            self.assertEqual(out["reader29_offset_um"],0.)
            self.assertEqual(out["reader28_offset_um"],4.681)
            self.data[self.segment,29]["support"][1,0] = 0
            with self.assertRaisesRegex(ValueError,"disagree"):
                reader(self.crop,maps=["28","29"],restored="restored")

    def test_reject_ambiguous_inputs(self):
        for args in ({},dict(store="store",maps=["a","b"]),dict(maps=["a","b"]),
                     dict(maps=["a"],restored="restored")):
            with self.assertRaises(ValueError):
                reader(self.crop,**args)
        self.crop["august_nearest_yx"][0,0,0] = -1
        with self.assertRaisesRegex(ValueError,"August pixel"):
            reader(self.crop,maps=["a","b"],restored="restored")


if __name__=="__main__":
    unittest.main()
