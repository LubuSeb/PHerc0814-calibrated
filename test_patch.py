"""Behavior checks for both verified patch routes. No network or renderer."""
import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import patch_numpy as sampler
from render_patch import VerifiedCrop, bounds, plan, replay
from stackcheck import sha

ID = "20260225160055"


class Requests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(bounds([9990,9912],[3214,8131],[128,128]),([3200,8064],[256,256]))
        self.assertEqual(bounds([9990,9912],[9989,9911],[1,1]),([9984,9856],[6,56]))
        self.assertEqual(bounds([2560,2540],[768,2432],[128,108]),([768,2432],[128,108]))
        for y,x,h,w in [(-1,5,1,1),(1,4,0,1),(0,9,1,2),(4,1,-1,1),(1,False,1,1),
                        (1.,1,1,1),(1,2,70,1),(4,1,1,-1)]:
            with self.assertRaises(ValueError):
                bounds([10,10],[y,x],[h,w])

    def test_estimate(self):
        for mode, start, size, expected in (
                ("fine",[3214,8131],[128,128],21),("fine",[3200,8192],[128,128],8),
                ("coarse28",[776,2036],[128,128],12),("coarse",[776,2036],[128,128],12),
                ("coarse28",[768,2432],[128,108],4)):
            data, files, tiles = plan(ID,mode,start,size)
            self.assertEqual(len(files),expected+8)
            self.assertEqual(data["blocks"],expected)
            self.assertEqual(data["raw_MiB"],expected*2)
            self.assertEqual(len(tiles),data["tiles"])

    def test_no_fetch(self):
        with tempfile.TemporaryDirectory() as work, patch("render_patch.cache_meshes") as fetch:
            d = Path(work)
            args = argparse.Namespace(segment=ID,mode="fine",start=[3214,8131],size=[128,128],
                                      output=d/"out",plan=True,cache=d/"cache",fetch=True,
                                      ct=None,mesh=None,renderer=None,limit_mib=41)
            with contextlib.redirect_stdout(io.StringIO()):
                replay(args)
                args.plan = False
                with self.assertRaisesRegex(ValueError,"budget"):
                    replay(args)
                args.limit_mib = 42
                args.output = args.cache/"experiment"
                with self.assertRaisesRegex(ValueError,"separate"):
                    replay(args)
            fetch.assert_not_called()
            self.assertEqual(list(d.iterdir()),[])


class Crop(unittest.TestCase):
    def setUp(self):
        self.data = (np.arange(109*128*131,dtype="i4")%251).astype("u1").reshape(109,128,131)
        self.data[:,127,128] = 0
        self.p = dict(segment=ID,mode="fine",start_yx=[127,127],size_yx=[1,4],
                      full_zyx=[109,128,131],native_start_yx=[0,0],
                      native_size_yx=[128,131],pitch_um=2.399,tiles=2)
        self.tiles = {(0,i):self.data[:,:,i:i+128] for i in [0,128]}
        self.checks = {k:(sha(v.tobytes()),int(v[23:85].any(axis=0).sum()))
                       for k,v in self.tiles.items()}

    def test_clipped_and_blank(self):
        crop = VerifiedCrop(self.p,self.checks)
        with self.assertRaises(ValueError):
            crop.fields()
        for (r,c),v in self.tiles.items():
            crop.visit(r,c,v)
        fields = crop.fields()
        np.testing.assert_array_equal(fields["depth_zyx"],self.data[:,127:,127:])
        np.testing.assert_array_equal(fields["support"],[[True,False,True,True]])
        self.assertEqual(fields["offsets_um"][54],0)
        self.assertEqual(crop.forward,2)

    def test_palindrome_cannot_prove_direction(self):
        # A nonempty array with repeating bytes can look identical when reversed.
        tile = np.arange(109*128*131,dtype="u1").reshape(109,128,131)[:,:,:128]
        self.assertTrue(np.array_equal(tile,tile[::-1]))
        count = int(tile[23:85].any(axis=0).sum())
        crop = VerifiedCrop(self.p,{(0,0):(sha(tile.tobytes()),count)})
        crop.visit(0,0,tile)
        self.assertEqual(crop.forward,0)

    def test_damage(self):
        a,b = list(self.tiles.values())
        for tile in [a[::-1],np.zeros_like(a),b,a.astype("i2")]:
            with self.assertRaises(ValueError):
                VerifiedCrop(self.p,self.checks).visit(0,0,tile)
        with self.assertRaisesRegex(ValueError,"support"):
            VerifiedCrop(self.p,{(0,0):(sha(a.tobytes()),0)}).visit(0,0,a)


class Rays(unittest.TestCase):
    def test_slivers(self):
        p,_,tiles = plan(ID,"coarse28",[768,2432],[128,108])
        self.assertEqual(p["aligned_support"],3248)
        self.assertEqual(tiles[0,0][1],3248)
        p,_,tiles = plan("20260226121302","coarse",[2304,128],[56,128])
        self.assertEqual(tiles[0,0][1],576)

    def test_symmetric_even_and_odd(self):
        # A monotonic Z ramp, half offsets and ties to even.
        arr = np.broadcast_to(np.arange(128,dtype="u1")[:,None,None],(128,)*3).tobytes()
        geom = (np.array([[2,3,66]],"f"),np.array([[0,0,1]],"f"),
                np.array([2,3,66],"f"),np.array([[True,False]]))
        for d in (28,29,109):
            keys = sampler.plan(geom,d)
            v = sampler.compute(geom,d,keys,lambda key:arr)
            self.assertEqual(keys,[(0,0,0)])
            np.testing.assert_array_equal(v[:,0,0],np.rint(66+(d-1)/2-np.arange(d)))
            self.assertFalse(v[:,0,1].any())
        with self.assertRaises(ValueError):
            sampler.compute(geom,109,[],lambda k:arr)
        with self.assertRaises(ValueError):
            sampler.compute(geom,109,keys,lambda k:arr[:-1])

    def test_neighbor_at_fractional_boundary(self):
        p = np.array([[127.5, 256.25, 582*128+60]],"f")
        g = p,np.array([[0,0,1]],"f"),p[0],np.array([[True]])
        keys = sampler.plan(g,109)
        self.assertEqual(keys,[(582,2,0),(582,2,1)])
        data = sampler.compute(g,109,keys,lambda k:bytes([20+k[2]*8])*128**3)
        self.assertTrue((data==24).all())

    def test_no_surface(self):
        grid = np.full((2,2,3),-1,dtype="f")
        geom = sampler.geometry(grid,9.362,[40,40],[0,0])
        self.assertEqual(sampler.plan(geom,28),[])
        pixels = sampler.compute(geom,28,[],self.fail)
        self.assertEqual(pixels.shape,(28,40,40))
        self.assertFalse(pixels.any())


if __name__=="__main__":
    unittest.main()
