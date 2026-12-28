"""Spatial invariants for the lossless chart viewer."""
import base64
import unittest

import imagecodecs
import numpy as np

import chart_view as viewer


class Tiles(unittest.TestCase):
    def test_odd_edges_and_flags(self):
        shape = (513,527)
        a,b = np.indices(shape)
        left = (a%255).astype("u1")
        right = (b%255).astype("u1")
        scores = ((a*b)%255).astype("u1")
        flags = np.full(shape,15,"u1")
        flags[128,129] &= np.uint8(255-viewer.BASIC-viewer.CONTEXT)
        flags[141,140] &= np.uint8(255-viewer.ARCHIVE)
        flags[128,128] |= viewer.BEND
        data = (left,right,scores,flags)
        original = [a.copy() for a in data]
        out = list(viewer.encoded(data))
        self.assertEqual(len(out),5)
        for tag,k,n,buf in out:
            x,y = (int(i)*viewer.SIDE for i in tag.split("-")[1:])
            z = imagecodecs.png_decode(base64.b64decode(buf))
            self.assertEqual(z.size,4*n)
            top = np.split(z,4)
            if k==0:
                for layer,wanted in zip(top,data):
                    np.testing.assert_array_equal(layer,wanted[y:y+512,x:x+512])
            else:
                self.assertEqual(top[0].shape,(257,264))
                for layer,wanted in zip(top,data):
                    self.assertEqual(layer[-1,-1],wanted[-1,-1])
                self.assertEqual(top[2][64,64],0)
                self.assertTrue(top[3][64,64]&viewer.BEND)
                self.assertFalse(top[3][64,64]&viewer.CONTEXT)
                self.assertFalse(top[3][70,70]&viewer.ARCHIVE)
                self.assertEqual(top[0][70,70],0)
        for layer,wanted in zip(data,original):
            np.testing.assert_array_equal(layer,wanted)

    def test_bend_in_partial_group(self):
        flags = np.array([[13 | viewer.BEND,15],[0,15]], dtype="u1")
        plane = np.full_like(flags,147)
        left,right,scores,caution = viewer.reduce_images((plane,plane,plane,flags))
        self.assertEqual(int(caution[0,0]),viewer.BEND)
        for img in (left,right,scores):
            self.assertEqual(int(img[0,0]),0)

    def test_archive_rounding(self):
        values = np.arange(60,dtype=np.uint8).reshape((6,10))
        support = np.full_like(values,3)
        support[4,6] = 0
        axes = [np.array([0,.2]),np.array([0,.24,.25,.3,.49])]
        valid = np.ones((2,5),bool)
        valid[0,4] = False
        plane,mask = viewer.old_centers(values,support,axes,valid)
        np.testing.assert_array_equal(plane,[[0,4,5,6,0],[40,44,45,0,49]])
        np.testing.assert_array_equal(mask,[[1,1,1,1,0],[1,1,1,0,1]])
        axes[0][1] = .3
        with self.assertRaisesRegex(ValueError,"outside"):
            viewer.old_centers(values,support,axes,valid)

    def test_closest_point(self):
        a = np.zeros((300,100),bool)
        self.assertIsNone(viewer.pick(a,(254,9)))
        a[259,9] = a[249,9] = True
        self.assertEqual(viewer.pick(a,(254,9)),[9,249])
        self.assertEqual(viewer.pick(a,(255,9)),[9,259])


if __name__=="__main__":
    unittest.main()
