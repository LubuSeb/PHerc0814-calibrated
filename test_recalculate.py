"""Independent score checks for ties, class imbalance and empty subsets."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from recalculate import agreement, checked, summarize


class AgreementTests(unittest.TestCase):
    def test_tied_positives(self):
        y = np.array([1.,0.,1.,0.,1.,0.],dtype="f")
        p = np.array([.5,.9,.9,.5,.5,.1],dtype="f")
        got = agreement(y,p,True)
        positive = p[y>=.5]
        negative = p[y<.5]
        gaps = positive[:,None]-negative
        self.assertAlmostEqual(got["auc"],np.mean((gaps>0)+.5*(gaps==0)))
        self.assertAlmostEqual(got["ap"],np.mean([(y[p>=q]>.5).mean() for q in positive]))
        self.assertEqual(got["values"],3)
        self.assertEqual(got["jaccard"],3/5)
        self.assertEqual(got["both"],3)

    def test_preserve_large_rank_sums(self):
        n = 227379
        p = np.arange(n,dtype="f")
        # A single adjacent swap has an exact probability cost of one pair.
        k = 9348
        y = (p >= n-k).astype("f")
        p[n-k-1:n-k+1] = p[n-k-1:n-k+1][::-1].copy()
        got = agreement(y,p)
        self.assertAlmostEqual(got["auc"],1-1/(k*(n-k)),places=14)

    def test_missing_and_constant(self):
        q = np.array([.3,.3,.3])
        p = np.array([0.,.5,1.])
        a,b = agreement(q,p),agreement(p,q)
        self.assertIsNone(a["rho"])
        self.assertIsNone(a["ap"])
        self.assertIsNone(a["auc"])
        self.assertEqual(b["rho"],0.)
        self.assertEqual(b["auc"],.5)
        self.assertAlmostEqual(b["ap"],2/3)
        self.assertEqual(summarize({"s":dict(first=a,second=b)},"first","second"),{})
        with self.assertRaises(ValueError):
            agreement(p,p[:2])

    def test_wrong_table(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"input.npz"
            p.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError,"Different table"):
                checked(p,"0"*64)


if __name__ == "__main__":
    unittest.main()
