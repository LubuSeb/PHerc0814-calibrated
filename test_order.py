"""Finished-stack diagnostics, independent of geometry or the model."""
import json
from pathlib import Path
import tempfile
import unittest

import imagecodecs
import numpy as np

from check_order import classify,compare,from_stack,layout
from stackcheck import sha


class OrderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/".zgroup").write_text(json.dumps({"zarr_format":2}))
        self.shape=[28,129,257]
        self.arr=np.broadcast_to(np.arange(28,dtype="u1")[:,None,None],(28,128,128)).copy()
        p=self.root/"0"
        p.mkdir()
        (p/".zarray").write_text(json.dumps(dict(shape=self.shape,chunks=list(self.arr.shape),
            zarr_format=2,dtype="|u1",order="C",fill_value=0,compressor=dict(id="blosc"),
            filters=None,dimension_separator="/")))
        for a,b in [(0,0),(0,1),(1,0),(1,2)]:
            self.place(a,b,self.arr)
        self.place(0,2,np.full_like(self.arr,71))
        self.reference=from_stack(self.root)

    def place(self,r,c,arr,level=3):
        file=self.root/f"0/0/{r}/{c}"
        file.parent.mkdir(exist_ok=True,parents=True)
        file.write_bytes(imagecodecs.blosc_encode(arr.tobytes(),level=level))

    def test_exact_and_reencoded(self):
        self.place(0,0,self.arr,level=8)
        out=compare(self.root,self.reference)
        self.assertTrue(out["level0_equal"])
        self.assertEqual(out["counts"],dict(forward=4,reverse=0,symmetric=1,blank=1,
                                             unmatched=0,missing=0,unreadable=0))
        # Nonzero fill outside the logical 1 x 1 edge is not data.
        p=self.arr.copy()
        p[:,1:,:]=0
        p[:,:,1:]=0
        self.place(1,2,p)
        self.assertTrue(compare(self.root,self.reference)["level0_equal"])

    def test_one_contrary_tile(self):
        self.place(1,2,self.arr[::-1])
        out=compare(self.root,self.reference)
        self.assertEqual(out["observed_order"],"mixed")
        self.assertFalse(out["level0_equal"])
        self.assertEqual(out["counts"]["forward"],3)
        self.assertEqual(out["tiles"][-1],dict(yx=[128,256],result="reverse"))

    def test_unrelated_and_missing(self):
        # Reversing the selected 17 planes does not reverse a 28-plane stack.
        altered=self.arr.copy()
        altered[6:23]=self.arr[6:23][::-1]
        self.place(0,1,altered)
        (self.root/"0/0/1/0").unlink()
        (self.root/"0/0/1/2").write_bytes(imagecodecs.blosc_encode(b"short"*120))
        out=compare(self.root,self.reference)
        self.assertEqual(out["counts"],dict(forward=1,reverse=0,symmetric=1,blank=1,
                                             unmatched=1,missing=1,unreadable=1))
        self.assertFalse(out["level0_equal"])
        self.assertEqual(out["observed_order"],"forward-only matches")

    def test_no_direction_on_symmetric_signal(self):
        zeros=np.zeros_like(self.arr)
        code=sha(zeros.tobytes())
        self.assertEqual(classify(zeros,True,code),"blank")
        both=np.minimum(self.arr,self.arr[::-1])
        self.assertEqual(classify(both,False,sha(both.tobytes())),"symmetric")
        self.assertEqual(classify(zeros,False,sha(both.tobytes())),"unmatched")

    def test_stale_headers_on_candidate_or_reference(self):
        # A consolidated reader can use this fill instead of the direct zero.
        header=json.loads((self.root/"0/.zarray").read_bytes())
        header["fill_value"]=95
        other={"zarr_consolidated_format":1, "metadata":{".zgroup":{"zarr_format":2},"0/.zarray":header}}
        for name in (".zmetadata","zarr.json","0/zarr.json",".zarray","0/.zgroup"):
            with self.subTest(name=name):
                p=self.root/name
                p.write_text(json.dumps(other))
                with self.assertRaisesRegex(ValueError,"Unexpected"):
                    compare(self.root,self.reference)
                with self.assertRaisesRegex(ValueError,"Unexpected"):
                    from_stack(self.root)
                p.unlink()

    def test_refuse_different_grid_or_layout(self):
        with self.assertRaisesRegex(ValueError,"shape"):
            compare(self.root,([28,129,256],[]))
        p=self.root/"0/.zarray"
        h=json.loads(p.read_bytes())
        h["fill_value"]=1
        p.write_text(json.dumps(h))
        with self.assertRaisesRegex(ValueError,"full-depth"):
            layout(self.root)


if __name__=="__main__":
    unittest.main()
