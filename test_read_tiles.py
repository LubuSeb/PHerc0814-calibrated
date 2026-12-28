from dataclasses import replace
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import imagecodecs
import numpy as np

import build_tile_index as maker
import read_tiles as rt


class Reply(BytesIO):
    def __init__(self, data, status=206, region="bytes 4-6/7", length="3", coding="identity"):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range":region, "Content-Length":length, "Content-Encoding":coding}
        self.consumed = 0

    def read(self, n):
        self.consumed += 1
        return super().read(n)


class Stub:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout):
        self.headers = dict(request.header_items())
        self.url = request.full_url
        return self.response


class Slices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parts = [dict(name="a", bytes=7, offset=0), dict(name="b", bytes=9, offset=7)]
        self.s = rt.Span("a", 7, 4, 3)
        self.u = rt.Span("b", 9, 0, 4)
        self.prefix = "https://example.invalid/release"

    def test_exact_cut(self):
        self.assertEqual(rt.ranges(4,3,self.parts), (self.s,))
        self.assertEqual(rt.ranges(7,4,self.parts), (self.u,))
        self.assertEqual(rt.ranges(4,7,self.parts), (self.s,self.u))
        with self.assertRaises(ValueError):
            rt.ranges(4,7,[self.parts[1]])
        for offset, length in ((-1,2), (0,0), (15,2)):
            with self.assertRaises(ValueError):
                rt.ranges(offset,length,self.parts)

    def test_bytes(self):
        (self.root/"a").write_bytes(b"0123456")
        get = rt.local_reader(self.root)
        self.assertEqual(get(self.s), b"456")
        with self.assertRaises(ValueError):
            get(self.u)
        (self.root/"b").write_bytes(b"1234")
        with self.assertRaises(ValueError):
            get(self.u)

    def test_response(self):
        op = Stub(Reply(b"abc"))
        get = rt.remote_reader(self.prefix+"/",op)
        self.assertEqual(get(self.s),b"abc")
        self.assertEqual(op.url,self.prefix+"/a")
        self.assertEqual(op.headers["Range"],"bytes=4-6")
        self.assertEqual(op.headers["Accept-encoding"],"identity")

    def test_reject_ignored_range_before_body(self):
        for r in (Reply(b"abcdefg",status=200), Reply(b"abc",region="bytes 3-5/7"),
                  Reply(b"abc",region="bytes 4-6/8"), Reply(b"abc",coding="gzip"),
                  Reply(b"abc",length="4")):
            with self.assertRaises(ValueError):
                rt.remote_reader(self.prefix, Stub(r))(self.s)
            self.assertEqual(r.consumed,0)

    def test_wrong_payload_size(self):
        for r in (Reply(b"ab"), Reply(b"abcd",length=None)):
            with self.assertRaises(ValueError):
                rt.remote_reader(self.prefix, Stub(r))(self.s)

    def test_public_urls(self):
        for path in ("http://example.invalid/a","file:/a","https:///a",
                     self.prefix+"?query",self.prefix+"#id","https://user@localhost/path"):
            with self.assertRaises(ValueError):
                rt.remote_reader(path)
        with self.assertRaises(ValueError):
            rt.SecureRedirect().redirect_request(None,None,302,"",{},"http://example.invalid/")

    def test_index(self):
        sid = "20260225160055"
        shape, blocks = rt.plan(sid,"fine",[3214,8131],[128,128])
        self.assertEqual(shape,[109,9990,9912])
        self.assertEqual([(t.row,t.col) for t in blocks],[(25,63),(25,64),(26,63),(26,64)])
        self.assertEqual(sum(r.length for t in blocks for r in t.reads),7083463)
        self.assertTrue(all(s.name.endswith(".part001") for t in blocks for s in t.reads))
        _, (cut,) = rt.plan(sid,"fine",[3840,4352],[128,128])
        self.assertEqual([s.name[-7:] for s in cut.reads],["part001","part002"])
        _, (one,) = rt.plan(sid,"fine",[3840,4352],[128,128],joined=True)
        self.assertEqual(one.digest,cut.digest)
        self.assertEqual(one.reads[0].length,sum(v.length for v in cut.reads))
        with patch.object(rt, "INDEX", "0"*64):
            with self.assertRaises(ValueError):
                rt.plan(sid,"fine",[0,0],[1,1])

    def test_wrong_render_or_tile(self):
        sid = "20260225160055"
        start, size = [3840,4352], [128,128]
        shape, plan = rt.plan(sid,"fine",start,size)
        with self.assertRaisesRegex(ValueError, "renderer"):
            rt.extract(sid, "coarse28",start,size,shape,plan,None,None,set())
        other = [replace(plan[0],decoded="0"*64)]
        with self.assertRaisesRegex(ValueError,"references"):
            rt.extract(sid, "fine",start,size,shape,other,None,None,set())

    def test_archive_header(self):
        import struct
        stream = BytesIO(struct.pack("<4s5H3I2H", b"PK\x03\x04",20,8,0,0,0,0,0,0,1,0) + b"x")
        entry = zipfile.ZipInfo("x")
        entry.header_offset, entry.flag_bits = 0, 8
        entry.compress_size = entry.file_size = 512
        self.assertEqual(maker.body_start(stream,entry,559),31)
        with self.assertRaises(ValueError):
            maker.body_start(stream,entry,560)
        entry.compress_type = zipfile.ZIP_DEFLATED
        with self.assertRaises(ValueError):
            maker.body_start(stream,entry,559)

    def test_limits(self):
        for start,size in [([1,1],[128,128]),([0,0],[0,20]),([-1,1],[1,1]),([True,1],[1,1])]:
            with self.assertRaises(ValueError):
                list(rt.positions([29,128,128],start,size))

    def test_simultaneous_cache_misses(self):
        blob = b"verified compressed bytes"
        path = rt.blob_path(self.root, rt.sha(blob))
        self.assertFalse(path.exists())
        rt.cache_verified(path, blob)
        rt.cache_verified(path, blob)
        self.assertEqual(path.read_bytes(), blob)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_conflicting_cache_writer(self):
        blob = b"verified compressed bytes"
        for wrong in (b"partial", blob[::-1]):
            path = rt.blob_path(self.root, rt.sha(blob))
            path.write_bytes(wrong)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                rt.cache_verified(path, blob)
            self.assertEqual(path.read_bytes(), wrong)

    def test_cache_storage_failure(self):
        path = rt.blob_path(self.root, "1"*64)
        with patch.object(rt, "publish", side_effect=PermissionError("read-only")):
            with self.assertRaises(PermissionError):
                rt.cache_verified(path, b"x")

    def test_empty_and_clipped(self):
        empty = rt.Block(0,0,rt.sha(bytes(28*128*128)),None,())
        filled = np.full((28,128,128),80,np.uint8)
        filled[:,3,:] = 0
        data = imagecodecs.blosc_encode(filled)
        lengths = [2,len(data)-2]
        spans = tuple(rt.Span(str(i),n,0,n) for i,n in enumerate(lengths))
        block = rt.Block(0,1,rt.sha(filled[:,:,:3].tobytes()),rt.sha(data),spans)
        parts = [data[:2],data[2:]]
        cache = self.root / "cache"

        def go(b, reader=None):
            hits = rt.inspect_cache([empty,b],cache)
            trusted = ([28,128,131], [empty.decoded,block.decoded])
            with patch.object(rt, "pins", return_value=trusted):
                return rt.extract("test","coarse28",[1,123],[8,8],[28,128,131],
                                  [empty,b],reader,cache,hits)

        with self.assertRaises(ValueError):
            go(block)
        with self.assertRaises(ValueError):
            go(block,lambda s: b"x")
        self.assertFalse(cache.exists())
        wrong = imagecodecs.blosc_encode(np.zeros_like(filled))
        with self.assertRaisesRegex(ValueError, "decoded"):
            go(replace(block,digest=rt.sha(wrong)),lambda s:wrong[:2] if s.name=="0" else wrong[2:])
        self.assertFalse(cache.exists())
        out = go(block,lambda s:parts[int(s.name)])
        self.assertEqual(out["depth_zyx"].shape,(28,8,8))
        self.assertEqual(int(out["support"].sum()),21)
        self.assertTrue(np.all(out["depth_zyx"][:,:,:5]==0))
        reread = go(block)
        for k,v in out.items():
            np.testing.assert_array_equal(reread[k],v)
        with self.assertRaises(ValueError):
            go(replace(block,decoded="0"*64))
        (cache/(block.digest+".blosc")).write_bytes(b"x"*len(data))
        with self.assertRaises(ValueError):
            go(block)

    def test_preflight(self):
        args = ["read_tiles.py", "20260225160055", "fine", "--start", "3214", "8131",
                "--base", self.prefix, "--fetch"]
        out = self.root/"crop.npz"
        with patch.object(rt, "remote_reader") as remote, patch("sys.stdout", new=StringIO()):
            with patch("sys.argv",args+["--plan"]):
                rt.main()
            with patch("sys.argv",args+["--save",str(out),"--max-mib","6"]):
                with self.assertRaises(ValueError):
                    rt.main()
            self.assertFalse(out.exists())
            out.write_bytes(b"existing")
            with patch("sys.argv",args+["--save",str(out)]):
                with self.assertRaises(ValueError):
                    rt.main()
            self.assertEqual(out.read_bytes(),b"existing")
            remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
