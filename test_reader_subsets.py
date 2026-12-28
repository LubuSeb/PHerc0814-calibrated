import unittest

import numpy as np

from reader_subsets import evaluate, scores


def sample(a=0):
    d = dict(canonical=np.array([0.,1.,0.,1.]),
             tile=np.array([[1,2,4],[1,2,4],[1,4,6],[1,4,6]],dtype=np.int32),
             pooled=np.array([0,60000,0,50000],dtype=np.uint16),
             native=np.array([0,50000,0,60000],dtype=np.uint16))
    d["tile"][2:,0] += a
    for name in ("dedup","owner","sibling","ultra"):
        d[name] = np.array([True,False,True,False])
    return d


class TestSubsets(unittest.TestCase):
    def test_across_charts(self):
        r = evaluate([("s",sample()),("t",sample(2))])
        self.assertEqual(len(r["spatial"]),3)
        common = r["spatial"]["1,2,4"]
        self.assertEqual(common["ids"],["s","t"])
        self.assertEqual(common["size"],4)
        self.assertEqual(common["after"]["paired"]["rho"],0.)
        self.assertEqual(r["pooled"]["pooled"]["n"],8)
        self.assertEqual(r["groups"]["excluding_sibling"]["t"]["pooled"]["positives"],2)

    def test_ties_above_half_range(self):
        m = scores(sample(),slice(None))
        self.assertEqual(m["paired"]["rho"],1.)
        self.assertEqual(m["paired"]["auc"],1.)
        self.assertEqual(m["paired"]["values"],2)

    def test_tile_shape(self):
        d = sample()
        d["tile"] = d["tile"][:,:2]
        with self.assertRaises(ValueError):
            evaluate([("s",d)])

    def test_one_missing_segment(self):
        d = sample()
        d["tile"][:] = [1,2,4]
        r = evaluate([("s",d),("t",sample(1))])
        self.assertIsNotNone(r["spatial"]["1,2,4"]["after"]["native"]["rho"])
        self.assertEqual(r["spatial"]["1,2,4"]["size"],6)
