"""Round-trip a full-depth 128-pixel case with partial edges and empty blocks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import imagecodecs
import numpy as np

import read_stack as rs
from stackcheck import sha


class DepthTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.entries = {}
        self.cube = np.zeros((28,129,257),"u1")
        self.cube[:,:,:128] = (1+np.arange(28))[:,None,None]
        self.cube[:,128,256] = np.arange(28)
        self.cube[:,127:,128:132] = np.arange(28)[:,None,None]
        self.codes = []
        for y in range(0,129,128):
            for x in range(0,257,128):
                a = self.cube[:,y:y+128,x:x+128]
                self.codes.append(sha(a.tobytes()))
                if not a.any():
                    continue
                tile = np.full((28,128,128),91,"u1")
                tile[:,:a.shape[1],:a.shape[2]] = a
                self.entries[f"stack.zarr/0/0/{y//128}/{x//128}"] = imagecodecs.blosc_encode(tile)
        self.identity = ("s","coarse28",{},9.362,list(self.cube.shape),self.codes)

    def write(self, name):
        path = self.root / name
        raw = dict(self.entries)
        raw["verified.json"] = b"{}"
        raw["SHA256SUMS"] = "".join(f"{sha(v)}  {k}\n" for k,v in raw.items()).encode()
        with zipfile.ZipFile(path,"x") as archive:
            for k,v in raw.items():
                archive.writestr("sample/"+k,v)
        return path

    def test_same_crop_in_zip_and_folder(self):
        z = self.write("good.zip")
        with zipfile.ZipFile(z) as archive:
            archive.extractall(self.root/"elsewhere")
        with patch.object(rs,"describe",return_value=self.identity):
            for f in (z,self.root/"elsewhere/sample"):
                data = rs.crop(f,[125,121],[4,136])
                self.assertEqual(data["touched"],6)
                np.testing.assert_array_equal(data["depth_zyx"],self.cube[:,125:,121:])
                np.testing.assert_array_equal(data["support"],self.cube[6:23,125:,121:].any(0))
                np.testing.assert_allclose(data["offsets_um"][13:15],[-4.681,4.681])
                for a,b in [([-1,1],[1,1]),([0,256],[1,2]),([128,0],[2,1]),([0,0],[1,0])]:
                    with self.assertRaises(ValueError):
                        rs.crop(f,a,b)

    def test_reversed_or_missing_even_after_rehash(self):
        name = "stack.zarr/0/0/0/0"
        self.entries[name] = imagecodecs.blosc_encode(self.cube[::-1,:128,:128].copy())
        reversed_file = self.write("reversed.zip")
        del self.entries[name]
        missing = self.write("missing.zip")
        with patch.object(rs,"describe",return_value=self.identity):
            for f in (reversed_file,missing):
                with self.assertRaisesRegex(ValueError,"depth data"):
                    rs.crop(f,[3,5],[1,1])
                # The fast path deliberately checks only touched positions.
                data = rs.crop(f,[128,256],[1,1])
                self.assertEqual(data["depth_zyx"][27,0,0],27)

    def test_extra_missing_or_duplicate_member(self):
        z = self.write("extra.zip")
        with zipfile.ZipFile(z,"a") as out:
            out.writestr("sample/unexpected",b"1")
        with self.assertRaisesRegex(ValueError,"unexpected"):
            rs.check(z)
        with self.assertRaisesRegex(ValueError,"checksum"):
            rs.identities({"x","SHA256SUMS","verified.json"},lambda name:("0"*64+"  x\n").encode()*2)
        for key in ["../key","/root","stack//0","other\\name",":drive"]:
            self.assertFalse(rs.safe_name(key))
        with self.assertRaisesRegex(ValueError,"folder containing"):
            rs.identities({"x","SHA256SUMS"},lambda name:("0"*64+"  y\n").encode())

    def test_metadata_and_depth_slices(self):
        self.assertEqual(rs.slab("fine"),(23,85))
        self.assertEqual(rs.slab("coarse28"),rs.slab("coarse"))
        self.assertEqual(rs.slab("coarse"),(6,23))
        self.assertEqual(rs.MODES,{"fine":109,"coarse28":28,"coarse":29})


if __name__=="__main__":
    unittest.main()
