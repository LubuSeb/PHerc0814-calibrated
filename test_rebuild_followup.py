"""Small, synthetic CT-only checks independent of model, network and annotations."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rebuild_followup as tool
from windows import sha


class Response(BytesIO):
    status = 200


class Rebuild(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(cores=[[1024,1024],[1024,1152]],shape=[6000,6000],
                        windows=[[y,x] for y in (896,1024) for x in (896,1024,1152)],
                        blocks=[[y,x] for y in range(6,11) for x in range(6,12)],
                        source="sample/surface-volumes/raw.zarr/")
        self.pos = (8,8)
        self.key = tool.key(self.cfg,self.pos)
        self.block = np.broadcast_to(np.arange(109,dtype="u1")[:,None,None],(109,128,128)).tobytes()
        self.files = {self.key:dict(sha256=sha(self.block))}

    def test_select_one(self):
        groups, order, blocks = tool.selection(self.cfg,[0])
        self.assertEqual(len(blocks),25)
        self.assertEqual(len(order),4)
        self.assertEqual(groups[0],order)
        self.assertEqual(order[0],(896,896))

    def test_select_two(self):
        groups, order, blocks = tool.selection(self.cfg,[0,1])
        self.assertEqual((len(groups),len(order),len(blocks)),(2,6,30))

    def test_reject_incomplete(self):
        for chosen in ([-1],[2],[]):
            with self.assertRaises(ValueError):
                tool.selection(self.cfg,chosen)
        self.cfg["blocks"].pop()
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            tool.selection(self.cfg,[1])

    def test_preflight_without_network(self):
        with patch.object(tool.urllib.request,"urlopen") as net:
            for fetch,limit in [(True,tool.BLOCK-1),(False,tool.BLOCK)]:
                with self.assertRaises(ValueError):
                    tool.acquire(self.root,self.cfg,self.files,[self.pos],fetch,limit)
            net.assert_not_called()

    def test_native_block_read(self):
        with patch.object(tool.urllib.request,"urlopen",return_value=Response(self.block)):
            a=tool.acquire(self.root,self.cfg,self.files,[self.pos],True,tool.BLOCK)
        b=tool.acquire(self.root,self.cfg,self.files,[self.pos],False,0)
        expected = np.arange(23,85,dtype="u1")
        for read in (a,b):
            data=read(*self.pos)
            self.assertEqual(data.shape,(62,128,128))
            np.testing.assert_array_equal(data[:,0,0],expected)
        (self.root/self.key).write_bytes(self.block[::-1])
        with self.assertRaises(ValueError):
            tool.acquire(self.root,self.cfg,self.files,[self.pos],False,0)(*self.pos)

    def test_bad_network_block_is_never_cached(self):
        for raw in (self.block[:-1],self.block+b"X",self.block[::-1]):
            with patch.object(tool.urllib.request,"urlopen",return_value=Response(raw)):
                with self.assertRaises(ValueError):
                    tool.acquire(self.root,self.cfg,self.files,[self.pos],True,tool.BLOCK)
            self.assertFalse((self.root/self.key).exists())

    def test_damaged_local_input_blocks_other_transfers(self):
        other = (7,8)
        files = {**self.files,tool.key(self.cfg,other):self.files[self.key]}
        path = self.root/self.key
        path.parent.mkdir(parents=True)
        path.write_bytes(b"partial")
        with patch.object(tool.urllib.request,"urlopen") as net:
            with self.assertRaisesRegex(ValueError,"Unexpected bytes"):
                tool.acquire(self.root,self.cfg,files,[other,self.pos],True,2*tool.BLOCK)
            net.assert_not_called()

    def test_arrangement(self):
        def read(y,x):
            return np.full((62,128,128),y*10+x,np.uint8)
        tile = tool.materialize(read,self.cfg["shape"],"native")(896,1024)
        self.assertEqual(tile.shape,(62,256,256))
        self.assertEqual(tile[0,::128,::128].tolist(), [[78,79],[88,89]])

    def test_three_methods_and_reference(self):
        read = lambda y,x:np.full((62,128,128),100,np.uint8)
        volume = np.full((62,256,256),100,np.uint8)
        inputs = [dict(yx=p,volume=sha(volume.tobytes()),support=sha(volume.any(0).tobytes()))
                  for p in self.cfg["windows"]]
        proof = {m:inputs for m in tool.MODES}
        reference = {m:np.ones((2,128,128),np.float32) for m in tool.MODES}
        subset=tool.selection(self.cfg,[0,1])
        def unit(data,model):
            return np.ones((256,256),np.float32),data.any(0)
        with patch.object(tool.canonical,"predict",side_effect=unit) as predict, redirect_stdout(StringIO()):
            result=tool.replay(self.cfg,proof,reference,subset,read,object())
            self.assertEqual(predict.call_count,18)
            for record in result["modes"].values():
                self.assertEqual(record["different"],0)
                self.assertEqual(record["positions"],32768)
            inputs[0]["volume"]="0"*64
            with self.assertRaisesRegex(ValueError,"Wrong native input"):
                tool.replay(self.cfg,proof,reference,subset,read,None)


    def test_exact_half_and_binary_crossings(self):
        a = np.array([0., .5, .499, .5, .7, .3], "f4")
        b = np.array([0., .499, .5, .5, .701, .299], "f4")
        r = tool.differences(a, b)
        self.assertEqual((r["changed_calls"], r["to_positive"], r["to_negative"]), (2,1,1))
        self.assertEqual((r["positions"], r["different"]), (6,4))
        self.assertAlmostEqual(r["max_difference"], .001)
        self.assertNotEqual(r["score_sha256"], r["reference_sha256"])

    def test_mismatch_and_nan(self):
        a = np.array([.3, .7], "f4")
        for b in (a[:1], a.astype(float), np.array([.3, np.nan], "f4")):
            with self.assertRaises(ValueError):
                tool.differences(a, b)

    def test_signed_zero(self):
        a = np.zeros(2, "f4")
        r = tool.differences(a, -a)
        self.assertEqual(r["different"], 0)
        self.assertEqual(r["changed_calls"], 0)
        self.assertNotEqual(r["score_sha256"], r["reference_sha256"])


if __name__=="__main__":
    unittest.main()
