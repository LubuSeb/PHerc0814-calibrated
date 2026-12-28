"""Offline release selection, reuse, byte budgets and failed transfers."""
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import get_selection as m
import handoff


class Reply(BytesIO):
    def __init__(self, raw, status=200, **headers):
        super().__init__(raw)
        self.status = status
        self.headers = headers


class Source:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def open(self, request, timeout):
        self.calls.append(request.full_url)
        return next(self.replies)


class Selection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.example = "20260226110425"
        self.i = handoff.read_index()
        self.blob = b"example payload"
        self.item = dict(name="part", bytes=len(self.blob), sha256=hashlib.sha256(self.blob).hexdigest())
        self.base = "https://example.org/release"
        self.dest = self.root / "part"
        out = patch("sys.stdout", new=StringIO())
        out.start()
        self.addCleanup(out.stop)

    def test_examples(self):
        for sid, renderer, maps, n, size in [
              (self.example,"coarse28",False,3,326375580),
              ("20260225160055","fine",False,7,7911344481),
              ("20260225160055","coarse28",False,3,263195568),
              (None,None,False,52,68764287030), (None,None,True,8,2612116567),
              (None,"coarse28",False,8,1257437609)]:
            plan = m.plan(self.i,sid,renderer,maps)
            self.assertEqual(len(plan),n)
            self.assertEqual(sum(p["bytes"] for p in plan),size)
            self.assertTrue(all(b["bytes"] <= 1_900_000_000 for b in plan))

    def test_every_combination(self):
        for sid in sorted({p["segment"] for p in self.i["pairs"]})+[None]:
            for renderer in (None,"fine","coarse28"):
                for maps in (False,True):
                    plan = m.plan(self.i,sid,renderer,maps)
                    names = handoff.archives(handoff.pick(self.i["pairs"],sid,renderer),maps)
                    self.assertEqual({p["name"].split(".part")[0] for p in plan},
                                     {Path(f).name for f in names})
                    self.assertEqual(sum(b["bytes"] for b in plan),
                                     sum(self.i["packages"][f]["bytes"] for f in names))

    def test_wrong_zip(self):
        r = next(r for r in self.i["pairs"] if r["renderer"]=="fine")
        self.i["packages"][r["depth_zip"]]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"inventories"):
            m.plan(self.i,r["segment"],"fine",False)

    def test_existing_joined_zip(self):
        sid = "20260225160055"
        d = self.root / "Depth"
        d.mkdir()
        name = f"PHerc0814-{sid}-depth109.zip"
        path = d / name
        path.touch()
        single = m.plan(self.i,sid,"fine",False,self.root)
        self.assertEqual(len(single),3)
        self.assertEqual([e["local_zip"] for e in single if "local_zip" in e],[sid])
        self.assertEqual(sum(e["bytes"] for e in single),7911344481)
        self.assertFalse(any(".part" in e["name"] for e in single))
        mixed = m.plan(self.i,None,None,False,self.root)
        self.assertEqual(len(mixed),48)
        self.assertEqual(sum(e["bytes"] for e in mixed),68764287030)
        self.assertEqual(len(m.plan(self.i,sid,"fine",True,self.root)),2)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            m.missing(self.root,single)
        (self.root/name).touch()
        with self.assertRaisesRegex(ValueError,"one copy"):
            m.plan(self.i,sid,"fine",False,self.root)

    def test_never_request_joined_file(self):
        entry = dict(self.item,local_zip=self.example)
        http = Source([])
        with self.assertRaisesRegex(ValueError,"disappeared"):
            m.missing(self.root,[entry])
        with self.assertRaisesRegex(ValueError,"disappeared"):
            m.get([entry],self.root,self.base,100,http)
        self.assertFalse(http.calls)
        self.dest.write_bytes(self.blob)
        self.assertEqual(m.missing(self.root,[entry]),[])
        m.check_locations(self.root,[entry])

    def test_late_ambiguity(self):
        entry = dict(self.item,subdir=Path("Review"))
        self.dest.write_bytes(self.blob)
        m.check_locations(self.root,[entry])
        (self.root/"Review").mkdir()
        (self.root/"Review/part").write_bytes(self.blob)
        with self.assertRaisesRegex(ValueError,"one copy"):
            m.check_locations(self.root,[entry])

    def test_flat_and_nested(self):
        item = dict(self.item,subdir=Path("Depth"))
        self.assertEqual(m.missing(self.root,[item]),[item])
        (self.root/"Depth").mkdir()
        (self.root/"Depth/part").write_bytes(self.blob)
        self.assertEqual(m.missing(self.root,[item]),[])
        self.dest.write_bytes(self.blob)
        with self.assertRaisesRegex(ValueError,"one copy"):
            m.missing(self.root,[item])

    def test_existing(self):
        self.dest.write_bytes(self.blob[::-1])
        with self.assertRaises(ValueError):
            m.missing(self.root,[self.item])
        self.assertEqual(self.dest.read_bytes(),self.blob[::-1])

    def test_download(self):
        http = Source([Reply(self.blob)])
        m.get([self.item],self.root,self.base+"/",len(self.blob),http)
        self.assertEqual(http.calls,[self.base+"/part"])
        self.assertEqual(m.missing(self.root,[self.item]),[])
        self.assertEqual(self.dest.read_bytes(),self.blob)
        m.get([self.item],self.root,self.base,100,http)
        self.assertEqual(len(http.calls),1)

    def test_refused_before_network(self):
        http = Source([])
        for base,limit in [(self.base,0),("http://example.org/",123),
                           (self.base+"?query",123),(self.base+"#x",123),
                           ("https://user@localhost/",123), (self.base,-1)]:
            with self.assertRaises(ValueError):
                m.get([self.item],self.root,base,limit,http)
        self.assertFalse(http.calls)
        self.assertFalse(self.dest.exists())

    def test_invalid_transfers(self):
        for response in [Reply(self.blob[::-1]),Reply(self.blob[:-1]),Reply(self.blob+b"t"),
                         Reply(self.blob,206),Reply(self.blob,**{"Content-Range":"bytes 1-4/10"}),
                         Reply(self.blob,**{"Content-Encoding":"gzip"}),
                         Reply(self.blob,**{"Content-Length":"123"})]:
            with self.assertRaises(ValueError):
                m.receive(response,self.root,self.item)
            self.assertFalse(list(self.root.iterdir()))

    def test_resume_by_file(self):
        other = dict(self.item,name="other")
        http = Source([Reply(self.blob),Reply(b"")])
        with self.assertRaises(ValueError):
            m.get([self.item,other],self.root,self.base,100,http)
        self.assertEqual(m.missing(self.root,[self.item,other]),[other])
        m.get([other],self.root,self.base,100,Source([Reply(self.blob)]))
        self.assertEqual(m.missing(self.root,[self.item,other]),[])

    def test_parallel_publication(self):
        self.dest.write_bytes(self.blob)
        m.receive(Reply(self.blob),self.root,self.item)
        self.dest.write_bytes(self.blob[::-1])
        with self.assertRaises(ValueError):
            m.receive(Reply(self.blob),self.root,self.item)
        self.assertEqual(self.dest.read_bytes(),self.blob[::-1])

    def test_redirect(self):
        with self.assertRaises(ValueError):
            m.ReleaseRedirect().redirect_request(None,None,302,"",{},"http://example.org")

    def test_requires_explicit_selection(self):
        for argv in [[], ["--segment",self.example,"--all"], ["--all","--fetch"],
                     ["--all","--base",self.base], ["--all","--max-mib","-2"]]:
            with patch("sys.argv",["get_selection.py",*argv]), patch("sys.stderr",new=StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    m.main()
                self.assertEqual(exc.exception.code,2)

    def test_plan_never_fetches(self):
        with patch("sys.argv",["get_selection.py","--all"]), patch.object(m,"get") as get:
            m.main()
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
