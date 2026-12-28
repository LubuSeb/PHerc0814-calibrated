"""Replay snapshot, source copies, CT plan enforcement and input failures. No network."""
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import replay_bridge as replay
from restore import sha


class Response(io.BytesIO):
    def __init__(self, data, status, span):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": span}


class GateTest(unittest.TestCase):
    def test_population_and_block_plans(self):
        m = replay.manifest()
        self.assertEqual(len(m["rows"]), 19)
        self.assertEqual(set(m["scans"]), {"20250804134230", "20261223201937"})
        cases = 0
        for sid, v in m["rows"].items():
            if v["restored"]:
                self.assertIsNone(v["before"])
                self.assertIsNotNone(v["geometry"])
                if v["after"] is not None:
                    self.assertIn("after_blocks", v)
                if v["geometry"] != v["after"]:
                    self.assertIn("geometry_blocks", v)
            else:
                self.assertEqual(v["after"], v["before"])
                self.assertIsNone(v["geometry"])
            for name in ("after_blocks", "geometry_blocks"):
                if name not in v:
                    continue
                cases += 1
                self.assertEqual(set(v[name]), set(m["scans"]))
                for scan, blocks in v[name].items():
                    spec = m["scans"][scan]
                    self.assertGreater(len(blocks), 0)
                    self.assertEqual(len(blocks), len(set(blocks)))
                    for key in blocks:
                        self.assertIn(key, spec["pixels"])
                        outer = "/".join(str(int(x)//16) for x in key.split("/"))
                        self.assertIn(outer, spec["index"])
        self.assertEqual(cases, 10)
        self.assertEqual(sum(r["before"] is not None for r in m["rows"].values()), 13)
        self.assertEqual(sum(r["after"] is not None for r in m["rows"].values()), 18)

    def test_wrong_source_and_crlf(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            f = base / "file"
            f.write_bytes(b"sample\r\n")
            replay.verified_subset(base, base / "sandbox", {"file": sha(b"sample\n")})
            self.assertEqual((base / "sandbox" / "file").read_bytes(), b"sample\n")
            with self.assertRaises(ValueError):
                replay.verified_subset(base, base / "other", {"file": sha(b"bad")})
            self.assertFalse((base / "other").exists())

    def test_http_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            c = replay.Inputs(Path(d), False)
            url = "https://example.invalid/slice"
            with patch.object(replay, "urlopen", side_effect=AssertionError):
                with self.assertRaises(FileNotFoundError):
                    c.get(url, "ab", 2, sha(b"ab"))
            c.fetch = True
            span = (7, 8, 11)
            for data, status, header in [(b"ab", 200, ""), (b"ab", 206, "bytes 5-6/11"),
                                         (b"a", 206, "bytes 7-8/11"), (b"ac", 206, "bytes 7-8/11")]:
                with self.subTest(data=data, status=status):
                    with patch.object(replay, "urlopen", return_value=Response(data, status, header)):
                        with self.assertRaises(ValueError):
                            c.get(url, "ab", 2, sha(b"ab"), span)
                    self.assertFalse((Path(d) / "ab").exists())
            with patch.object(replay, "urlopen", return_value=Response(b"ab", 206, "bytes 7-8/11")):
                self.assertEqual(c.get(url, "ab", 2, sha(b"ab"), span), b"ab")
            (Path(d) / "ab").write_bytes(b"ac")
            with patch.object(replay, "urlopen", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    c.get(url, "ab", 2, sha(b"ab"), span)

    def test_decode_check_before_use(self):
        raw = np.zeros((64,)*3, np.uint8)
        entry = dict(file="20250804134230-example", pixels={"0/0/0": sha(raw.tobytes())})
        cache = replay.Inputs(Path("."), False)
        original = object()
        array = SimpleNamespace(mem={(0,0,0):raw}, version=3, chunk=(64,)*3, dtype=np.uint8, per=(16,)*3,
                                load=lambda chunks:None, pool=SimpleNamespace(shutdown=lambda:None))
        namespace = SimpleNamespace(fetch=original, Volume=lambda *a, **k:array)
        plan = {"20250804134230":["0/0/0"]}
        s = replay.Raster(cache, {"sample":entry})
        with s.load(namespace, plan) as result:
            self.assertIs(result["20250804134230"], array)
            with self.assertRaises(ValueError):
                namespace.fetch(next(iter(s.bases)), "zarr.json")
        self.assertIs(namespace.fetch, original)
        raw[-1, -1, -1] = 1
        with self.assertRaises(ValueError):
            with replay.Raster(cache, {"sample":entry}).load(namespace, plan):
                self.fail("Accepted a different CT cube")
        self.assertIs(namespace.fetch, original)

    def test_abort_before_worker_drain(self):
        spec = dict(file="20250804134230-dummy", pixels={"0/0/0": "not used"})
        cache = replay.Inputs(Path("."), False)
        old = object()
        observations = []
        def delayed():
            observations.append(namespace.fetch is old)
            with self.assertRaises(ValueError):
                namespace.fetch(next(iter(reader.bases)), "zarr.json")
        def stop(chunks):
            raise FileNotFoundError("missing range")
        array = SimpleNamespace(version=3, chunk=(64,)*3, dtype=np.uint8, per=(16,)*3,
                                load=stop, pool=SimpleNamespace(shutdown=delayed))
        namespace = SimpleNamespace(fetch=old, Volume=lambda *a, **k:array)
        reader = replay.Raster(cache, {"example":spec})
        with self.assertRaises(FileNotFoundError):
            with reader.load(namespace, {"20250804134230": ["0/0/0"]}):
                self.fail("Failed load returned a volume")
        self.assertEqual(observations, [False])
        self.assertIs(namespace.fetch, old)

    def test_border_validation(self):
        key = np.zeros((384, 384), dtype=np.float32)
        ink = SimpleNamespace(alike=lambda x,y: 0.0)
        self.assertTrue(replay.describe(ink, key, key)["constant"])
        for v in (np.nan, 1.4, -0.01):
            bad = key.copy()
            bad[0, 0] = v
            with self.assertRaises(ValueError):
                replay.describe(ink, key, bad)
            with self.assertRaises(ValueError):
                replay.describe(ink, bad, key)

    def test_depth_phase(self):
        sid = "20260226110425"
        field = np.arange(28, dtype=np.uint8)[:,None,None]
        with patch("read_stack.crop", return_value=dict(segment=sid, mode="coarse28", depth_zyx=field)):
            points = replay.from_depth(lambda a:a.ravel(), Path("."), sid, [0,0])
            self.assertEqual(points.tolist(), list(range(5,22)))
        with patch("read_stack.crop", return_value=dict(segment=sid, mode="coarse", depth_zyx=field)):
            with self.assertRaises(ValueError):
                replay.from_depth(lambda a:a, Path("."), sid, [0,0])


if __name__ == "__main__":
    unittest.main()
