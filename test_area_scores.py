"""Small independent checks on the area comparison and lattice convention."""
import unittest

import numpy as np

from area_scores import QUERIES, SHIFTS, TARGETS, evaluate, pair, rho, surrounded, top


def table():
    rc = np.indices((4, 5)).reshape(2,-1).T * 16
    x = np.arange(20, dtype=float)/20.
    data = {"origins":rc}
    for key in ("slab_keep","supported","context"):
        data[key] = np.ones(20,bool)
    for k in QUERIES + TARGETS + ("new_byte","cubic_byte","native_byte","support_fraction"):
        data[k] = x.copy()
    for k in SHIFTS:
        data["native_"+k] = x.copy()
    data["cubic"] = x[::-1]
    return data


class Comparison(unittest.TestCase):
    def test_interior_neighbors(self):
        a = table()
        expected = np.array([6,7,8,11,12,13])
        m = a["slab_keep"]
        np.testing.assert_array_equal(np.flatnonzero(surrounded(a["origins"],m)),expected)
        m[7] = False
        self.assertFalse(surrounded(a["origins"],m).any())

    def test_cutoff_ties(self):
        x = np.array([1.,1.,.5,.5,.5])
        self.assertFalse(top(x,2)[1])
        ids, split = top(x,3)
        self.assertTrue(split)
        np.testing.assert_array_equal(ids,[True,True,True,False,False])
        self.assertTrue(pair(x,x)["split_tie"])
        self.assertIsNone(rho(np.ones(3),np.arange(3)))
        self.assertIsNone(pair(x[:0],x[:0]))
        self.assertAlmostEqual(rho(np.array([1,1,2,2]),np.arange(4)),2/np.sqrt(5))

    def test_separate_denominators(self):
        a = table()
        a["slab_keep"][0] = False
        a["supported"][3] = False
        a["context"][[3,4]] = False
        r = evaluate(a)
        self.assertEqual([r[k]["boxes"] for k in ("all","conservative","shared","complete")],
                         [20,19,18,17])
        s = r["all"]["comparisons"]
        self.assertAlmostEqual(s["new:native"]["rho"],1.)
        self.assertAlmostEqual(s["cubic:native"]["rho"],-1.)
        self.assertEqual(s["new:native"]["overlap"],2)
        self.assertEqual(s["cubic:native"]["overlap"],0)

    def test_empty_support_and_small_regions(self):
        a = table()
        a["context"][:] = False
        a["supported"][:] = False
        r = evaluate(a)
        self.assertIsNone(r["shared"]["comparisons"]["new:native"])
        self.assertIsNone(r["all"]["regions"]["256"]["minimum"])

    def test_reject_unmatched_inputs(self):
        for k, i, v in (("supported",1,False),("new",1,np.nan),("cubic",4,1.3),
                        ("origins",1,[0,0]),("origins",3,[3,48])):
            with self.subTest(field=k):
                t = table()
                t[k][i] = v
                with self.assertRaises(ValueError):
                    evaluate(t)


if __name__ == "__main__":
    unittest.main()
