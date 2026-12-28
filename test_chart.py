import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

import chart_export as ce
import chart_geometry as cg
import chart_scores as cs
from windows import Plan


class ChartBlend(unittest.TestCase):
    def setUp(self):
        self.shape = (513,643)
        self.valid = np.ones(self.shape,bool)
        self.valid[155,43] = False
        self.mesh = np.ones(self.shape,bool)
        self.bend = np.zeros(self.shape,np.uint8)
        self.ys,self.xs = [0,128,256,257],[0,128,256,384,387]
        self.val = np.array([.02+i/50 for i in range(20)],"f").reshape(4,5)

    def inputs(self):
        for y,vals in zip(self.ys,self.val):
            mask = self.valid[y:y+256]
            center = mask.astype(np.uint8)*131
            yield y,self.xs,np.broadcast_to(vals[:,None,None],(5,256,256)),mask,center

    def test_terminal_strides(self):
        self.assertEqual(cg.starts(513),self.ys)
        self.assertEqual(cg.starts(643),self.xs)
        self.assertEqual(cg.starts(512),[0,128,256])
        self.assertEqual(cg.starts(256),[0])
        with self.assertRaises(ValueError):
            cg.starts(255)
        num,den,valid,c = ce.blend(self.shape,self.inputs())
        self.assertEqual(c[155,43],0)
        self.assertAlmostEqual(den[325,438],.000127402177895,places=10)
        z,mask,context,stats = ce.screen(num,den,valid,self.mesh,self.bend)
        self.assertAlmostEqual(float(z[325,438]),.2839528322,places=7)
        self.assertEqual(stats["supported"],305542)
        self.assertFalse(mask[155,43])
        self.assertFalse(mask[1,128])
        self.assertTrue(mask[240,70])
        self.assertFalse(context[240,70])
        self.assertTrue(context[240,256])
        self.assertEqual(z[~mask].max(),0)
        # Reconstruct by an independent separable operator, including the nine-way overlap.
        def operator(n,starts):
            d = np.arange(n)[:,None]-np.array(starts)[None]
            return np.where((d>0)&(d<255),np.sin(np.pi*d/255)**2,0.)/127.5
        a,b = operator(513,self.ys),operator(643,self.xs)
        overlap = (a>0).sum(axis=1)[:,None]*(b>0).sum(axis=1)[None,:]
        self.assertEqual(int((overlap==9).sum()),15375)
        mass = a.sum(axis=1)[:,None]*b.sum(axis=1)[None,:]*self.valid
        np.testing.assert_array_equal(mask,mass>=1.e-6)
        ref = (a@self.val.astype(float)@b.T)*self.valid
        expected = np.divide(ref,mass,where=mask,out=np.zeros_like(ref))
        np.testing.assert_allclose(z,expected,rtol=0,atol=3e-7)

    def test_conflicting_strips_and_gaps(self):
        for index in (3,4):
            rows = list(self.inputs())
            r = list(rows[-1])
            r[index] = r[index].copy()
            r[index][0,0] = 0
            rows[-1] = r
            with self.assertRaisesRegex(ValueError,"Inconsistent"):
                ce.blend(self.shape,rows)
        with self.assertRaises(ValueError):
            ce.blend(self.shape,list(self.inputs())[:-1])
        with self.assertRaises(ValueError):
            ce.blend(self.shape,reversed(list(self.inputs())))

    def test_complete_context(self):
        num,den,valid,c = ce.blend(self.shape,self.inputs())
        self.bend[512,642] = 3
        z,mask,context,stats = ce.screen(num,den,valid,self.mesh,self.bend)
        self.assertEqual(stats["touch_bend"],1)
        self.assertTrue(mask[257,387])
        self.assertFalse(context[257,387])
        self.assertTrue(context[256,387])
        self.assertEqual(c[257,387],131)
        self.mesh[43,55] = False
        with self.assertRaisesRegex(ValueError,"beyond"):
            ce.screen(num,den,valid,self.mesh,self.bend)

    def test_chart_alignment(self):
        for sid in ("20260225160055","20260226123353"):
            plan = Plan(sid)
            r = ce.registration(sid,plan.shape.tolist())
            np.testing.assert_array_equal(r["offset_yx"],plan.offset)
            np.testing.assert_array_equal(r["knots_yx"],plan.knots)

    def test_images(self):
        num,den,valid,c = ce.blend(self.shape,self.inputs())
        z,mask,context,_ = ce.screen(num,den,valid,self.mesh,self.bend)
        values = z,mask,context,c,self.bend
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"maps"
            ce.save(folder,{},ce.images(*values))
            r = cs.read_json(folder/"registration.json")
            self.assertEqual(len(r["files"]),6)
            for k,arr in ce.images(*values):
                np.testing.assert_array_equal(arr,tifffile.imread(folder/k))
            with self.assertRaises(ValueError):
                ce.save(folder,{},ce.images(*values))


class Checkpoint(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.source = self.directory/"stack.zarr"
        self.path = self.directory/"rows"
        self.shape = [109,385,257]
        self.data = np.zeros(self.shape,np.uint8)
        self.data[54] = np.arange(257,dtype=int)%256
        self.data[23,0,0] = 9
        self.data[85,0,256] = 7
        hashes = [cs.digest(self.data[:,y:y+128,x:x+128]) for y in range(0,385,128)
                  for x in range(0,257,128)]
        self.expected = self.shape,hashes
        self.calls = []
        self.visits = []
        def block(path,shape,y,x):
            self.visits.append((y,x))
            return self.data[:,y:y+128,x:x+128],False
        for override in (patch.object(cs,"layout",return_value=self.shape),
                         patch.object(cs.Stack,"registration",return_value={}),
                         patch.object(cs,"block",side_effect=block)):
            override.start()
            self.addCleanup(override.stop)

    def run_rows(self,stop=None):
        def fake(raw):
            self.calls.append(cs.digest(raw))
            return raw[31].astype("f")/255
        return cs.score_rows("test",self.source,self.expected,{},fake,self.path,stop)

    def test_partial_then_complete(self):
        self.run_rows(1)
        self.assertEqual(len(self.calls),2)
        self.assertFalse((self.path/"complete.json").exists())
        self.visits.clear()
        self.run_rows()
        self.assertEqual(len(self.calls),6)
        self.assertEqual(len(self.visits),12)
        j = cs.read_json(self.path/"job.json")
        r = cs.read_json(self.path/"complete.json")
        result = ce.blend(self.shape[1:],ce.read_rows(self.path,j,r))
        np.testing.assert_array_equal(result[3],self.data[54])
        self.assertTrue(result[2][0,0])
        self.assertFalse(result[2][0,256])
        self.run_rows()
        self.assertEqual(len(self.calls),6)
        f = cs.row_path(self.path,128)
        f.write_bytes(f.read_bytes()+b"x")
        with self.assertRaisesRegex(ValueError,"receipt"):
            self.run_rows()
        with self.assertRaisesRegex(ValueError,"receipt"):
            list(ce.read_rows(self.path,j,r))

    def test_changed_layer_outside_used_depths(self):
        self.run_rows(1)
        self.data[0,0,0] += 1
        with self.assertRaisesRegex(ValueError,"Bad or missing block"):
            self.run_rows()
        self.assertEqual(len(self.calls),2)

    def test_mixed_jobs(self):
        self.run_rows(1)
        with self.assertRaisesRegex(ValueError,"Unexpected receipt"):
            cs.score_rows("different",self.source,self.expected,{},None,self.path)

    def test_missing_committed_row(self):
        self.run_rows()
        cs.row_path(self.path,128).unlink()
        with self.assertRaisesRegex(ValueError,"Missing committed"):
            self.run_rows()
        self.assertEqual(len(self.calls),6)


if __name__ == "__main__":
    unittest.main()
