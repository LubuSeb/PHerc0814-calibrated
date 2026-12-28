"""Registration, masking, depth reversal and crop tests with tagged arrays."""
import unittest

import numpy as np

from historical_depth import align, diagnostic, plan, read_square


class ArchivedDepth(unittest.TestCase):
    def test_depth_before_slice(self):
        a = np.arange(109, dtype=float)[:,None]**2
        q = diagnostic(a,a[::-1],slice(23,85))
        self.assertAlmostEqual(q["reversed"]["centered"],1.)
        self.assertEqual(q["reversed"]["mae"],0.)
        self.assertLess(q["as_stored"]["centered"],0)
        self.assertEqual(q["closer_by_trace"]["reverse"],1)

    def test_axis_mapping(self):
        spec = dict(old_ranges=[[0,2],[0,2]], size=6, step=1/40, offset=[.25,.5], origin=[0,0])
        x = np.ones((109,2,2),np.uint8)
        f = np.broadcast_to(np.arange(36,dtype=np.uint8).reshape(6,6)+1,(109,6,6)).copy()
        _, b = align(spec, x, f)
        np.testing.assert_allclose(b[0], [6.,8.,18.,20.])
        f[:,1,0] = 0
        x[:,1,1] = 0
        _, b = align(spec, x, f)
        np.testing.assert_allclose(b[0], [8.,18.])
        with self.assertRaises(ValueError):
            align(spec,x,np.zeros_like(f))

    def test_crop_straddling_edges(self):
        a = np.random.default_rng(42).integers(0,256,(109,136,157),dtype=np.uint8)
        b = read_square(a.shape,[113,99],[23,58],lambda y,x: a[:,y:y+128,x:x+128])
        np.testing.assert_array_equal(a[:,113:,99:], b)
        with self.assertRaises(ValueError):
            read_square(a.shape,[113,99],[24,58],None)

    def test_fixed_sites(self):
        records = plan()
        self.assertEqual(len(records),10)
        self.assertEqual(len({s["id"] for s in records.values()}),6)
        self.assertEqual(sum(s["size"]==384 for s in records.values()),2)


if __name__ == "__main__":
    unittest.main()
