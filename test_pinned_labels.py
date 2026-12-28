"""Tiny single-shard regression cases for the fixed September label reader."""
import json
from pathlib import Path
import tempfile
import unittest

import imagecodecs
import numpy as np

from pinned_labels import get, Raster, SENTINEL
from sampling_control import same
from windows import sha


def fixture():
    # Two independent Blosc blocks and two absent keys.
    conf = dict(index_location="end",chunk_shape=[512,512],
        codecs=[dict(name="bytes"),dict(name="blosc")],
        index_codecs=[dict(name="bytes",configuration=dict(endian="little")),dict(name="crc32c")])
    header = dict(shape=[816,911],dimension_names=["y","x"],data_type="uint8",
        fill_value=0,zarr_format=3,node_type="array",
        codecs=[dict(name="sharding_indexed",configuration=conf)],
        chunk_grid=dict(configuration=dict(chunk_shape=[1024,1024])))
    raw = bytes(512*512)
    data = b""
    grid = np.full((2,2,2),SENTINEL,dtype="<u8")
    for pos,value in [((0,0),1),((1,1),255)]:
        buf = imagecodecs.blosc_encode(bytes([value])*len(raw))
        grid[pos] = len(data),len(buf)
        data += buf
    # Only the outer hash is used for integrity. This parser fixture uses
    # four placeholder bytes at the position of the CRC field.
    return header,data,grid


class Pinned(unittest.TestCase):
    def test_straddles_both_axes(self):
        h,data,grid=fixture()
        r=Raster(h,data+grid.tobytes()+bytes(4),h["shape"])
        crop=r.crop(421,457,173)
        yy,xx=np.indices(crop.shape)
        np.testing.assert_array_equal(crop,((yy+421)<512)==((xx+457)<512))
        self.assertTrue(r.crop(814,909,2).all())
        for loc in [(814,909,3),(10,-1,1),(3,4,0)]:
            with self.assertRaises(ValueError):
                r.crop(*loc)

    def test_invalid_layout(self):
        h,data,grid=fixture()
        raw=data+grid.tobytes()+bytes(4)
        for key,val in (("shape",[816,912]),("fill_value",1),("dimension_names",["x","y"])):
            with self.subTest(field=key),self.assertRaises(ValueError):
                Raster({**h,key:val},raw,h["shape"])
        for val in [(0,2),(SENTINEL,3),(len(data),1),(0,0)]:
            grid[1,1]=val
            with self.assertRaises(ValueError):
                Raster(h,data+grid.tobytes()+bytes(4),h["shape"])
        with self.assertRaises(ValueError):
            Raster(h,b"x",h["shape"])

    def test_file_pin(self):
        path="PHerc0814/test.bin"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                get(path,sha(b"x"),tmp,False)
            p=Path(tmp)/path
            p.parent.mkdir()
            p.write_bytes(b"x")
            self.assertEqual(get(path,sha(b"x"),tmp,False),b"x")
            p.write_bytes(b"y")
            with self.assertRaises(ValueError):
                get(path,sha(b"x"),tmp,False)

    def test_report_precision(self):
        ref=dict(rows=[None,0.5],count=1)
        self.assertTrue(same(ref,json.loads(json.dumps(ref))))
        self.assertFalse(same(ref,dict(rows=[None,0.50001],count=1)))
        self.assertFalse(same(ref,dict(rows=[None,0.5],count=True)))
        self.assertFalse(same(ref,dict(rows=[None,0.5],count=1,other=2)))


if __name__=="__main__":
    unittest.main()
