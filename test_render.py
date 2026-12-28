"""Fast checks of the renderer's acceptance test, no network or renderer needed."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np

from render import cache_meshes, check_render, expected_blocks, prepare_ct, publish_proof
from stackcheck import check_stack
from windows import MASKS, Plan


class RenderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = self.root / "stack.zarr"
        self.segment = next(iter(MASKS))
        self.base = Plan(self.segment, True).base.tolist()

    def test_partial_mesh_cache_survives_offline_replay(self):
        from restore import sha
        keys = ["meshA","meshB"]
        files = ["meta.json","x.tif","y.tif","z.tif"]
        data = {(m+"/"+k):(m+"/"+k).encode() for m in keys for k in files}
        table = {self.segment:dict(meshes={m:dict(key=m,sha256={
            k:sha(data[m+"/"+k]) for k in files}) for m in keys})}
        def fetch(url,timeout):
            return io.BytesIO(data[url.split("/")[-2]+"/"+url.split("/")[-1]])
        root=self.root/"cache"
        (root/"meshA").mkdir(parents=True)
        for k in files:
            (root/"meshA"/k).write_bytes(data["meshA/"+k])
        with patch("render.verified_manifest",return_value=table):
            with patch("render.urlopen",side_effect=fetch) as online:
                cache_meshes(root,self.segment)
                self.assertEqual(online.call_count,4)
            with patch("render.urlopen",side_effect=AssertionError("unexpected network read")):
                cache_meshes(root,self.segment)
                for key,body in data.items():
                    self.assertEqual((root/key).read_bytes(),body)
                (root/"meshB/x.tif").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"Local copy changed"):
                    cache_meshes(root,self.segment)

    def fixture(self, nz, side, spacing, fill):
        def put(key, obj):
            file = self.stack / key
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(obj if isinstance(obj, bytes) else json.dumps(obj).encode())
        datasets = []
        put(".zgroup", dict(zarr_format=2))
        for level in range(6):
            pitch = spacing * 2**level
            datasets.append(dict(path=str(level), coordinateTransformations=[
                dict(type="scale", scale=[spacing,pitch,pitch]),
                dict(type="translation", translation=[0,(pitch-spacing)/2,(pitch-spacing)/2])]))
            n = side // (2**level)
            shape = [nz, min(n,128), min(n,128)]
            put(f"{level}/.zarray", dict(zarr_format=2, shape=[nz,n,n], chunks=shape, dtype="|u1",
                fill_value=0, order="C", dimension_separator="/", compressor=dict(id="blosc"), filters=None))
            if fill:
                raw = np.full(shape, fill, np.uint8)
                blob = imagecodecs.blosc_encode(raw.tobytes())
                for y in range((n+127)//128):
                    for x in range((n+127)//128):
                        put(f"{level}/0/{y}/{x}", blob)
        series = dict(metadata=dict(downsampling_method="mean"), datasets=datasets,
                      axes=[dict(name=k, unit="micrometer", type="space") for k in "zyx"])
        put(".zattrs", dict(canvas_size=[side,side], slice_step=1, num_slices=nz, source_group=0,
                            multiscales=[series]))

    def example(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return check_render(self.stack, self.segment, "example", self.base, [109,384,384], 2.399)

    def test_self_consistent_empty_pyramid_is_rejected(self):
        self.fixture(28, 384, 9.362, 0)
        check_stack(self.stack, [28,384,384], 9.362)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "signal blocks"):
            check_render(self.stack, self.segment, "coarse28", [0,0], [28,384,384], 9.362)
        self.assertEqual(expected_blocks(self.segment, "coarse28"), expected_blocks(self.segment, "coarse"))

    def test_postcheck_and_publication(self):
        self.fixture(109, 384, 2.399, 71)
        report = self.example()
        self.assertEqual(len(report["tiles"]), 9)
        with self.assertRaisesRegex(ValueError, "62 input planes"):
            publish_proof(self.root, report)
        self.assertFalse((self.root/"verified.json").exists())
        (self.stack/"0/0/1/1").unlink()
        with self.assertRaisesRegex(ValueError, "required content"):
            self.example()

    def test_bad_series_and_malformed_vectors(self):
        self.fixture(109,384,2.399,71)
        path = self.stack/".zattrs"
        clean = path.read_bytes()
        for key,bad in (("scale",2.399),("translation",[[0,1.1995,1.1995]]),
                        ("translation",[False,1.1995,1.1995]),("series",[0,200,300])):
            with self.subTest(key=key):
                item = json.loads(clean)
                series = item["multiscales"][0]
                if key=="series":
                    series["coordinateTransformations"]=[dict(type="translation",translation=bad)]
                else:
                    n = int(key=="translation")
                    series["datasets"][n]["coordinateTransformations"][n][key] = bad
                path.write_text(json.dumps(item))
                with self.assertRaises(ValueError):
                    self.example()

    def test_parent_and_headers(self):
        self.fixture(109, 384, 2.399, 71)
        last = self.stack / "5/0/0/0"
        saved = last.read_bytes()
        last.unlink()
        with self.assertRaisesRegex(ValueError, "Mean mismatch"):
            self.example()
        last.write_bytes(saved)
        attrs = self.stack/".zattrs"
        item = json.loads(attrs.read_bytes())
        item["multiscales"][0]["datasets"][3]["coordinateTransformations"][1]["translation"][1] += .5
        attrs.write_text(json.dumps(item))
        with self.assertRaisesRegex(ValueError, "Translation changed"):
            self.example()

    def test_overriding_headers(self):
        from types import SimpleNamespace
        (self.root/".zmetadata").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected .zmetadata"):
            prepare_ct(SimpleNamespace(ct=self.root, fetch=False), "scan", {})


if __name__ == "__main__":
    unittest.main()
