"""Small offline location tests. No network, model or native dependencies."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from locate_patch import choose, crop, run
from location_inputs import check_domain, database, download, r2_points, verify_may, CHUNK
from location_score import propose, rank, SHIFTS, measurements, warnings_for


class LocationTest(unittest.TestCase):
    def test_exact_shift_and_disjoint_center(self):
        a = np.random.default_rng(814).normal(100,16,(640,640))
        b = np.roll(a,(1,-3),axis=(0,1))
        first = propose({"ct":a},b)
        self.assertEqual(len(first),2)
        for v in first.values():
            self.assertEqual(v["shift"],[1,-3])
            self.assertGreater(v["margin"],0)
        np.testing.assert_array_equal(crop(a),crop(b,(1,-3)))
        out = measurements(a,b, first)
        for k in ("high","middle","low"):
            self.assertAlmostEqual(out["outer_ct_balanced"][k],1.)
        # Change every scored pixel and the four-pixel search halo.
        b[124:516,124:516] = 200-b[124:516,124:516]
        self.assertEqual(propose({"ct":a},b),first)
        out = measurements(a,b,first)
        self.assertAlmostEqual(out["outer_ct_balanced"]["high"],-1.)

    def test_flat_and_ambiguous(self):
        a = np.ones((640,640))
        with self.assertRaisesRegex(ValueError,"flat"):
            propose({"ct":a},a)
        match = rank([0.]*len(SHIFTS))
        self.assertEqual(match["shift"],[0,0])
        self.assertEqual(match["margin"],0)
        self.assertEqual(match["runner_up"],[-1,0])
        with self.assertRaisesRegex(ValueError,"Invalid score"):
            rank([np.nan]*len(SHIFTS))
        base = dict(high=.1,middle=.4,low=.5)
        loss = dict(high=-.05,middle=.5,low=.4)
        match["shift"] = [-4,0]
        self.assertEqual(len(warnings_for(match,base,loss)),5)

    def test_distinct_frames(self):
        index = database()
        first = "20260225160055-r1"
        self.assertEqual(choose(index,first,None),("20260225160055",[8458,5063]))
        with self.assertRaisesRegex(ValueError,"outside"):
            choose(index,None,("20260226123353","3264","2368"))
        digest = index["sha256"]["1/.zarray"]
        check_domain(np.array([[10140.99,11037.5,23359.1]]),"May",digest)
        for xyz in ([10141,0,0],[1,11038,7],[0,2,23360],[1,2,-1],[0,np.nan,1]):
            with self.assertRaisesRegex(ValueError,"Outside May"):
                check_domain(np.array([xyz],float),"May",digest)
        with self.assertRaisesRegex(ValueError,"Changed March"):
            check_domain(np.zeros((1,3)),"March",digest)

    def test_r2_inverse(self):
        tx = dict(schema_version="1.3.0", fixed_volume="20260309142202-2.399um-0.2m-78keV-masked.zarr",
                  transformation_matrix=[[2,0,0,1],[0,1,0,2],[0,0,1,3]],
                  deformation=dict(kernel="-r",inverse=dict(
                      centre=[3,4,0],scale=2.,control_points=[[3,4,0]],
                      affine=[[1,2,3],[0,1,0],[0,0,1],[0,0,0]],weights=[[.5,0,0]])))
        p = np.tile([[9.,12.,0.]],(1025,1))
        result = r2_points(p,tx)
        np.testing.assert_allclose(result,np.tile([[2.5,15.,4.]],(1025,1)))
        with self.assertRaisesRegex(ValueError,"transform"):
            r2_points(p,dict(tx,fixed_volume="May"))

    def test_missing_data_leaves_no_result(self):
        with tempfile.TemporaryDirectory() as temp:
            dirs = Path(temp)
            arg = argparse.Namespace(site=None,at=("20260225160055","7232","5568"),
                    renderer=None,cache=dirs/"cache",output=dirs/"view",fetch=False,r2=False,plan=False)
            with patch("locate_patch.prepare",side_effect=ValueError("incomplete source")):
                with self.assertRaisesRegex(ValueError,"incomplete source"):
                    run(arg,database())
                self.assertFalse(arg.output.exists())
            arg.output=arg.cache/"result"
            with self.assertRaisesRegex(ValueError,"separate"):
                run(arg,database())
            p=dirs/"chunk"
            p.write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError,"Incorrect local"):
                download(p,"unused",16,lambda z:z==b"complete",True)
            self.assertEqual(p.read_bytes(),b"partial")

    def test_prefer_stronger_pin(self):
        data = bytes(CHUNK)
        identifier = hashlib.md5(data,usedforsecurity=False).hexdigest()
        self.assertTrue(verify_may(data,None,identifier))
        self.assertFalse(verify_may(data,b"invalid",identifier))
        self.assertFalse(verify_may(data,None,None))
        self.assertFalse(verify_may(data[1:],None,identifier))


if __name__=="__main__":
    unittest.main()
