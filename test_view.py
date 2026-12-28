"""Lossless tile assembly and conservative display behavior at reduced scales."""
import base64
import unittest

import imagecodecs
import numpy as np

from map_view import reduction, tiles, SIDE


class OverviewTest(unittest.TestCase):
    def test_rounding_and_masks(self):
        # Even a single excluded contributor must be reflected in the overview.
        v = np.array([[[255,255,31],[128,129,31]],[[0,0,31],[39,1,23]]], "u1")
        self.assertEqual(reduction(v)[0,0].tolist(),[106,96,23])
        v[0,0] = [255,0,16]
        self.assertEqual(reduction(v)[0,0].tolist(),[106,0,16])
        v[0,0] = [0,0,0]
        self.assertEqual(reduction(v)[0,0].tolist(),[42,0,0])

    def test_supported_zero(self):
        v = np.zeros((3,5,3), "u1")
        v[...,2] = 31
        v[0,0,2] = 16
        mini = reduction(v)
        self.assertEqual(mini.shape,(2,3,3))
        self.assertEqual(mini[0,0].tolist(),[0,0,16])
        self.assertEqual(mini[1,2].tolist(),[0,0,31])
        self.assertEqual(reduction(mini)[0,0].tolist(),[0,0,16])

    def test_edges(self):
        # Last row and column replicate exactly, even for one-pixel tiles.
        a = np.zeros((3,1,3),"u1")
        a[2,0] = [45,133,31]
        self.assertEqual(reduction(a)[1,0].tolist(),[45,133,31])

    def test_multilevel(self):
        h,w = SIDE+1, 2*SIDE+17
        a = np.random.default_rng(42).integers(0,256,(h,w,3),dtype="u1")
        a[...,2] = 31
        a[:128,-80:,2] = 16
        a[:128,-80:,1] = 0
        src = [a,reduction(a),reduction(reduction(a))]
        seen = [np.zeros(p.shape[:2], np.uint8) for p in src]
        keys = set()
        for key,z,n,b64 in tiles(a):
            self.assertNotIn(key,keys)
            keys.add(key)
            depth,col,row = map(int,key[1:].split("-"))
            self.assertEqual(depth,z)
            decoded = imagecodecs.png_decode(base64.b64decode(b64))
            height,width = decoded.shape[:2]
            self.assertEqual(n,height*width)
            sl = np.s_[row*SIDE:row*SIDE+height,col*SIDE:col*SIDE+width]
            np.testing.assert_array_equal(decoded,src[z][sl])
            seen[z][sl] += 1
        self.assertEqual(len(keys),9)
        for mask in seen:
            self.assertTrue((mask==1).all())


if __name__=="__main__":
    unittest.main()
