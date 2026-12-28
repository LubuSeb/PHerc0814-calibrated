"""Regression tests for the depth inspector and local interval conventions."""
import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import depth_guard as guard
import depth_view as view
from canonical import file_hash
from restore import verified_manifest

ROOT = Path(__file__).resolve().parent
LIMITS = "c11bf972699fbe64f7c4b2291ca74144ab5934a753aeb89fcc04a297172f5760"


def polynomial(*rows):
    return tuple(np.asarray(c, dtype=float) for c in zip(*rows, strict=True))


class LocalIntervals(unittest.TestCase):
    def test_local_cubic_gaps(self):
        support = np.ones((8,9),bool)
        support[4,4] = False
        # The 4 x 4 site set starts at floor(q)-1, even when the
        # nearest site has signal. The final coordinate leaves the grid.
        q = np.array([[[2.1, 5.2, 1.99, 6.01]],[[2.1,5.2,1.99,4.2]]])
        self.assertEqual(view.gap_mask(support,q).tolist(),[[True,True,False,True]])

    def test_signed_bounds(self):
        # A local reversal can start and end between two planes. A root
        # on the boundary and a double root both require a warning.
        turn = polynomial((1,-.8,.12), (0,-1,42), (1,6,9), (0,0,1))
        second = polynomial((0,0,1), (0,0,1), (0,0,1), (0,1,31))
        result = guard.depths((turn,second),"fine")
        first, last, model, full = result
        self.assertEqual(list(first), [0,0,52,24])
        self.assertEqual(list(last), [54,95,108,108])
        self.assertEqual(list(model), [1,0,1,2])
        self.assertEqual(list(full), [1,1,1,2])

    def test_no_plane_connected_to_origin(self):
        # Both +/-0.5 positions pass pointwise, but the center fails.
        q = polynomial((1,0,-.01), (0,-1,.49), (0,1,.49))
        p = polynomial(*[(0,0,1)]*3)
        first,last,model,full = guard.depths((q,p),"coarse28")
        self.assertEqual(list(first),[-1,0,14])
        self.assertEqual(list(last),[-1,13,27])
        self.assertEqual(list(model),[1,1,1])
        self.assertEqual(list(full),[1,1,1])
        first,last,_,_ = guard.depths((q,p),"coarse")
        self.assertEqual(list(first),[-1,0,14])
        self.assertEqual(list(last),[-1,14,28])

    def test_distinct_slab_limits(self):
        p = polynomial((0,-1,8.25), (0,1,7.75))
        q = polynomial((0,0,1), (0,0,1))
        self.assertEqual(list(guard.depths((p,q),"coarse28")[2]),[1,0])
        self.assertEqual(list(guard.depths((p,q),"coarse")[2]),[0,1])
        for mode,depth in guard.MODES.items():
            first,last,model,full = guard.depths((q,q),mode)
            self.assertEqual(list(first),[0,0])
            self.assertEqual(list(last),[depth-1]*2)
            self.assertFalse(model.any() or full.any())

    def test_flat_mesh_direction(self):
        yy,xx=np.indices((4,4))
        grid=np.stack((xx,yy,xx*0),axis=-1).astype(float)
        n=np.zeros_like(grid)
        n[...,2]=1
        v,u=np.array([.12,1.,2.8]),np.array([.25,1.8,2.1])
        for sign,wanted in ((1,[0]*3),(-1,[1]*3)):
            coeff=guard.coefficients(grid,n*sign,v,u)
            self.assertEqual(list(guard.depths(coeff,"fine")[3]),wanted)
        with self.assertRaises(ValueError):
            guard.coefficients(grid,n*0,v,u)

    def test_endpoints(self):
        for sid,rec in verified_manifest().items():
            for mode in guard.MODES:
                dims=guard.layer_reference(sid,mode)["shape"][1:]
                for n,m in zip(rec["grid_rc"],dims,strict=True):
                    for left in [0,m-128]:
                        a=guard.axis(n,m,left,128,mode)
                        self.assertTrue(np.all(np.diff(a)>0))
                        self.assertGreaterEqual(a.min(),0)
                        self.assertLess(a.max(),n)
                    with self.assertRaises(ValueError):
                        guard.axis(n,m,m-127,128,mode)
            for s in ((0,0),tuple(q-128 for q in guard.layer_reference(sid,"fine")["shape"][1:])):
                archived=view.registration(sid,s)
                for t,n in zip(archived,rec["grid_rc"],strict=True):
                    self.assertGreaterEqual(t.min(),0)
                    self.assertLess(t.max(),20*n)

    def test_full_table(self):
        base=ROOT/"evidence"
        p=base/"depth-limits.json"
        # Normalize text line endings in the checkout.
        self.assertEqual(view.sha(p.read_bytes().replace(b"\r\n",b"\n")),LIMITS)
        meta=json.loads(p.read_bytes())
        self.assertEqual(file_hash(base/"depth-limits.npz"),meta["data"])
        count=0
        with np.load(base/"depth-limits.npz",allow_pickle=False) as t:
            self.assertEqual(len(t.files),18)
            for sid in verified_manifest():
                for mode,n in guard.MODES.items():
                    a=t[sid+"-"+mode]
                    item=meta["charts"][sid][mode]
                    self.assertEqual(a.shape,(item["wide"],6))
                    self.assertEqual(view.sha(a.tobytes()),item["records"])
                    r,c,f,l,m,w=a.T
                    self.assertTrue(np.all((w>0)&(w<=3)&((m&w)==m)))
                    self.assertTrue(np.all(((f==-1)&(l==-1))|((f>=0)&(l>=f)&(l<n))))
                    self.assertEqual(item["empty"],int((f==-1).sum()))
                    lo,hi=guard.slab(mode)
                    self.assertTrue(np.array_equal(m>0,(f==-1)|(f>lo)|(l<hi-1)))
                    self.assertEqual(int((m>0).sum()),item["model"])
                    self.assertEqual([int(((f>z)|(l<z)).sum()) for z in range(n)],
                                     item["affected_per_plane"])
                    count+=len(a)
                    if sid=="20260226123353" and mode!="fine":
                        np.testing.assert_array_equal(a[(r==1040)&(c==540),2:4],[[-1,-1]])
        self.assertEqual(count,213532)


class Viewer(unittest.TestCase):
    def test_examples(self):
        cases=view.packaged()
        self.assertEqual(len(cases),3)
        values=[[128,249,255,105],[110,60,52,102],[39,41,44,40]]
        nearest=[[125,216,237,94],[124,54,53,85],[39,41,40,37]]
        cubic=[[118,251,255,101],[106,54,49,98],[40,43,41,40]]
        positions=[[840,2100],[1079,459],[918,606]]
        for k,d in enumerate(cases):
            self.assertEqual([d["y"][64],d["x"][64]],positions[k])
            def decoded(key):
                return np.frombuffer(base64.b64decode(d[key],validate=True),dtype="u1").reshape(-1,128,128)
            for key,expected in [("fresh",values),("archive",nearest),("cubic",cubic)]:
                self.assertEqual(list(decoded(key)[[54,95,96,108],64,64]),expected[k])
            self.assertEqual(decoded("first")[0,64,64],1)
            self.assertEqual(decoded("last")[0,64,64],[109,96,109][k])
            self.assertEqual((decoded("last")<109).sum(),[0,4743,0][k])

    def test_no_data(self):
        sid,start,name,plane=view.CASES[0]
        with np.load(ROOT/"evidence"/"depth-examples.npz",allow_pickle=False) as t:
            zero={k[2:]:np.zeros_like(t[k]) for k in t.files if k.startswith("0_")}
            zero["corner"]=t["0_corner"]
        zero["first"].fill(-1)
        zero["last"].fill(-1)
        out=view.scene(sid,start,name,plane,zero)
        for k in ["first","last","near","gap","projected","archive","cubic","fresh"]:
            self.assertFalse(any(base64.b64decode(out[k])))
        zero["last"].fill(108)
        with self.assertRaises(ValueError):
            view.scene(sid,start,name,plane,zero)

    def test_crop_registration_and_support(self):
        sid,start,*_=view.CASES[0]
        mode="fine"
        pitch=guard.PITCH["fine"]
        fields=dict(segment=sid,mode=mode,start_yx=start,nominal_um=pitch,
                    full_zyx=guard.layer_reference(sid,mode)["shape"],
                    offsets_um=guard.planes(mode)*pitch,input_slice=guard.slab(mode),
                    depth_zyx=np.zeros((109,13,31),"u1"),support=np.zeros((13,31),bool))
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"test.npz"
            np.savez(p,**fields)
            self.assertEqual(guard.check_crop(p)[:3],(sid,mode,list(start)))
            tests=dict(start_yx=[-1,2],offsets_um=-fields["offsets_um"],nominal_um=9.362,
                       input_slice=[23,84],depth_zyx=fields["depth_zyx"][:28],
                       support=~fields["support"],full_zyx=[109,128,128],mode="coarse")
            for key,value in tests.items():
                with self.subTest(field=key),self.assertRaises(ValueError):
                    np.savez(p,**{**fields,key:value})
                    guard.check_crop(p)


if __name__=="__main__":
    unittest.main()
