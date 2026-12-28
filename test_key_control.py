from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import key_control as k


class MatchedModel(unittest.TestCase):
    def test_positions(self):
        expected = [([4480,6528],[6144,8064],182),([6912,5248],[8576,6912],196)]
        for draw, (a,b,n) in enumerate(expected,1):
            lo, stop, starts = k.layout(draw)
            self.assertEqual(lo.tolist(),a)
            self.assertEqual(stop.tolist(),b)
            self.assertEqual(n,len(starts))
            self.assertEqual(starts,sorted(set(starts)))
            self.assertEqual(starts[0],tuple(lo-128))
            self.assertEqual(starts[-1],tuple(stop-128))

    def test_full_area(self):
        # The old and corrected model runs must give the same projection
        # whenever the predicted field and its support are identical.
        lo, stop, starts = k.layout(2)
        out = np.full((256,256),.25,np.float32)
        flag = np.full(out.shape,True)
        score,used = k.assemble_field(2,[(out,flag)]*len(starts))
        self.assertTrue(used.all())
        np.testing.assert_array_equal(score,np.full(stop-lo,.25,np.float32))
        a,m = k.project(2,score,used)
        self.assertEqual(a.shape,(384,384))
        self.assertTrue(m.all())
        np.testing.assert_allclose(a,63/255,rtol=0,atol=1e-7)
        used[400,800] = False
        _,m = k.project(2,score,used)
        self.assertGreater((~m).sum(),0)
        self.assertLessEqual((~m).sum(),4)

    def test_footprint_coverage(self):
        for draw in (1,2):
            lo, stop, starts = k.layout(draw)
            raw = np.random.default_rng(draw).uniform(size=stop-lo).astype("f4")
            raw[0] = 0
            values = k.project(draw,raw,raw>0)[0]
            p = k.Plan(k.SID)
            q = p.canvas/(p.knots*20)
            c = [(np.arange(384)+i+.5)*ratio-.5-shift
                 for i,ratio,shift in zip(k.ORIGINS[draw-1],q,lo)]
            field = ndi.uniform_filter((raw*255).astype("u1").astype("f4")/255,4)
            expected = ndi.map_coordinates(field,np.meshgrid(*c,indexing="ij"),order=1,mode="nearest")
            np.testing.assert_array_equal(values,expected)

    def test_resume_wrong_condition(self):
        raw = np.ones((62,256,256),"u1")
        with tempfile.TemporaryDirectory() as d:
            args = (Path(d),"native",(512,256),raw,None,dict(weights='id'))
            example = np.zeros((256,256),np.float32),raw.any(0)
            with patch.object(k.canonical,"predict",return_value=example) as pred:
                self.assertEqual(k.stored(*args)[0].max(),0.)
                self.assertTrue(k.stored(*args)[1].all())
                pred.assert_called_once()
                with self.assertRaisesRegex(ValueError,"Wrong prediction"):
                    k.stored(*args[:-1],dict(weights='other'))
                raw[0,0,0] = 7
                with self.assertRaisesRegex(ValueError,"Wrong prediction"):
                    k.stored(*args)

    def test_inference_support_returned(self):
        raw = np.ones((62,256,256),"u1")
        with tempfile.TemporaryDirectory() as d:
            output = np.zeros((256,256),np.float32),np.zeros((256,256),bool)
            with patch.object(k.canonical,"predict",return_value=output):
                with self.assertRaisesRegex(ValueError,"support"):
                    k.stored(Path(d),"native",(512,256),raw,None,{})
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_rounding_control(self):
        q = k.Plan(k.SID)
        step = float(np.float32(2.399/187.24))
        pos = (7336 + q.offset[1])*step
        a = float(pos)*20-.5
        b = float(np.float32(pos))*20-.5
        self.assertEqual(int(a+.5),1879)
        self.assertEqual(int(b+.5),1880)
