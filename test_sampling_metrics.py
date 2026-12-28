from itertools import product
import unittest

import numpy as np

from sampling_metrics import measures, calculate


def example():
    xy = np.array([[0,0],[0,128],[512,512]],dtype=np.int32)
    group = dict(primary=xy[:2],broad=xy,strict=xy,spaced=xy[2:])
    y = np.indices((3,128,128))[2]%2 == 0
    m = {name:dict(origin=xy.copy(),score=score.astype(np.float32),support=np.ones_like(y),
                   missing_input=np.zeros(3,dtype=np.uint32))
         for name, score in (("fresh",y),("cubic",~y),("other",y))}
    return xy,group,y,m


class Metrics(unittest.TestCase):
    def test_tied_scores(self):
        for n in range(1,5):
            for labels in product([0,1],repeat=n):
                y = np.asarray(labels,dtype=bool)
                for probs in product([0.,.5,1.],repeat=n):
                    p = np.asarray(probs)
                    got = measures(y,p)
                    self.assertEqual(got["tp"] + got["fp"],int((p>=.5).sum()))
                    if y.any() and (~y).any():
                        precision = [np.mean(y[p>=v]) for v in p[y]]
                        pairs = [1. if a>b else .5 if a==b else 0. for a in p[y] for b in p[~y]]
                        self.assertAlmostEqual(got["auc"],np.mean(pairs))
                        self.assertAlmostEqual(got["ap"],np.mean(precision))
                    else:
                        self.assertIsNone(got["auc"])
                        self.assertIsNone(got["ap"])

    def test_context_and_support(self):
        xy,g,y,d = example()
        d["cubic"]["missing_input"][0] = 4
        d["cubic"]["support"][0,0,0] = False
        d["other"]["missing_input"][1] = 8
        d["other"]["support"][1,0,1] = False
        r = calculate(xy,g,y,d)
        v = r["groups"]["primary"]
        self.assertEqual(v["n"],32767)
        self.assertEqual(v["matched_all"]["n"],32766)
        self.assertEqual(v["alternatives"]["fresh vs cubic"]["complete"]["n"],16384)
        self.assertEqual(v["complete_all"]["n"],0)
        self.assertEqual(v["omit"]["0,0"],dict(n=0))
        shifts = r["primary_on_common_interior"]
        self.assertEqual(shifts["0,0"]["results"]["fresh"]["n"],2*126**2)
        self.assertGreater(shifts["0,0"]["delta"]["ap"],0)
        self.assertLess(shifts["0,-1"]["delta"]["ap"],0)

    def test_no_shared_support(self):
        xy,g,y,d = example()
        d["cubic"]["score"][:] = 0
        d["cubic"]["support"][:] = False
        d["cubic"]["missing_input"][:] = 128**2
        r = calculate(xy,g,y,d)
        self.assertEqual(r["groups"]["primary"]["n"],0)
        self.assertEqual(r["groups"]["primary"]["ap_by_core"]["undefined"],2)

    def test_bad_mask_and_grid(self):
        for what in ("duplicate","shifted","unknown","flag","nonzero","shape","scores"):
            xy,g,y,d = example()
            if what == "duplicate":
                xy[1] = xy[0]
            if what == "shifted":
                d["fresh"]["origin"][0,1] += 128
            if what == "unknown":
                g["spaced"] = np.array([[768,768]])
            if what == "flag":
                d["cubic"]["missing_input"][2] = 384*384+1
            if what == "nonzero":
                d["fresh"]["support"][1,0,0] = False
            if what == "shape":
                y = y[:,:-1]
            if what == "scores":
                d["fresh"]["score"][1,0,0] = np.nan
            with self.assertRaises(ValueError,msg=what):
                calculate(xy,g,y,d)
