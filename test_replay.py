"""Fast checks of masking, ordered blending, missing jobs and file integrity.

This fixture supplies synthetic intensities and known scores. It does not test
model quality. Use the documented real 384-pixel replay as an integration test.
"""
import json
from pathlib import Path
import tempfile
import unittest

import imagecodecs
import numpy as np
import tifffile

from assemble import assemble, blend, export
from canonical import SHA256
from score import identity, read_job
from windows import MASKS, Plan, Source, publish, sha


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = plan = Plan(next(iter(MASKS)), True)
        self.files = files = {}
        self.record = dict(id=plan.segment, example=True, origin_yx=plan.base.tolist(),
                           files=files, tiles=[])

        def put(key, data):
            p = self.root/key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files[key] = sha(data)

        datasets = []
        for i in range(6):
            pitch = 2.399 * 2**i
            datasets.append(dict(path=str(i),coordinateTransformations=[
                dict(type="scale",scale=[2.399,pitch,pitch]),
                dict(type="translation",translation=[0,(pitch-2.399)/2,(pitch-2.399)/2])]))
        series = dict(metadata=dict(downsampling_method="mean"),datasets=datasets,
                      axes=[dict(name=k,type="space",unit="micrometer") for k in "zyx"])
        attrs = dict(canvas_size=[384,384], source_group=0, num_slices=109, slice_step=1,
                     multiscales=[series])
        header = dict(chunks=[109, 128, 128], shape=[109, 384, 384], dtype="|u1", fill_value=0,
                      order="C", dimension_separator="/", compressor=dict(id="blosc"),
                      filters=None, zarr_format=2)
        put(".zgroup", json.dumps(dict(zarr_format=2)).encode())
        put(".zattrs", json.dumps(attrs).encode())
        put("0/.zarray", json.dumps(header).encode())
        for y in range(3):
            for x in range(3):
                value = np.full((109,128,128), 3*y+x+1, np.uint8)
                value[23:85, 6, 8] = 0  # Support must use only the selected 62 planes.
                key = f"0/0/{y}/{x}"
                put(key, imagecodecs.blosc_encode(value.tobytes()))
                self.record["tiles"].append(dict(key=key, start=(plan.base+[128*y,128*x]).tolist(),
                                                 physical=files[key], sha256=sha(value[23:85].tobytes())))
        self.proof = self.root/"proof.json"
        self.proof.write_text(json.dumps(self.record))
        self.source = self.reload()
        self.recipe = dict(**identity(self.source), weights=SHA256)
        self.job = self.root/"job.json"
        self.job.write_text(json.dumps(self.recipe))
        self.bank = read_job(self.root, self.source)
        self.truth = np.linspace(.05, .95, 384*384, dtype="f").reshape((384,384))

    def reload(self):
        return Source(self.plan, self.root, self.proof)

    def test_late_consolidation(self):
        (self.root/".zmetadata").write_text("{}")
        with self.assertRaisesRegex(ValueError,"Unexpected .zmetadata"):
            self.reload()

    def test_late_series_transform(self):
        path = self.root/".zattrs"
        item = json.loads(path.read_bytes())
        item["multiscales"][0]["coordinateTransformations"] = [
            dict(type="translation",translation=[0,200,300])]
        path.write_text(json.dumps(item))
        self.files[".zattrs"] = sha(path.read_bytes())
        self.proof.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError,"series transformation"):
            self.reload()

    def simulate(self, index):
        y, x = self.plan.starts[index] - self.plan.base
        raw = self.source.window(index)
        self.assertEqual(raw[0, 0, 0], 1+3*(y//128)+x//128)
        prob = self.truth[y:y+256,x:x+256]
        self.bank.save(index, raw, prob, np.any(raw,axis=0))

    def test_round_trip(self):
        a,b,c,d = self.plan.windows
        for index in (b,d,a):
            self.simulate(index)
        with self.assertRaises(FileNotFoundError):
            assemble(self.bank)
        self.simulate(c)
        with self.assertRaises(FileExistsError):
            self.simulate(c)
        dest = self.root/"maps"
        export(read_job(self.root,self.reload()),dest)
        with self.assertRaises(ValueError):
            export(self.bank,dest)
        score = tifffile.imread(dest/"probability.tif")
        valid = tifffile.imread(dest/"mask.tif") > 0
        self.assertEqual(valid.sum(), 128*128-1)
        self.assertFalse(valid[134,136])
        self.assertTrue(np.all(score[~valid] == 0))
        self.assertTrue(np.allclose(score[valid],self.truth[valid],rtol=0,atol=2e-7))

    def test_input_and_job_integrity(self):
        index = self.plan.windows[0]
        self.simulate(index)
        self.job.write_text(json.dumps({**self.recipe, "threads": 20}))
        with self.assertRaises(ValueError):
            read_job(self.root,self.source).load(index)
        payload = self.root/"0/0/1/1"
        payload.write_bytes((self.root/"0/0/1/0").read_bytes())
        with self.assertRaises(ValueError):
            self.reload().window(index)
        payload.unlink()
        with self.assertRaises(FileNotFoundError):
            self.reload().window(index)
        self.record["origin_yx"][0] += 128
        self.proof.write_text(json.dumps(self.record))
        with self.assertRaises(ValueError):
            self.reload()

    def test_incomplete_or_corrupt_window(self):
        a, b = self.plan.windows[:2]
        self.simulate(a)
        self.bank.name(b).write_bytes(self.bank.name(a).read_bytes())
        with self.assertRaises(ValueError):
            self.bank.load(b)
        with np.load(self.bank.name(a)) as data:
            content = dict(data)
        content["prob"][1,1] = .25
        np.savez(self.bank.name(a),**content)
        with self.assertRaises(ValueError):
            self.bank.load(a)
        order = self.plan.windows[::-1]
        with self.assertRaises(ValueError):
            blend(self.bank.load, order)

    def test_interrupted_write(self):
        def stop(stream):
            stream.write(b"partial")
            raise RuntimeError("interrupted")
        dest = self.root/"temporary"
        with self.assertRaises(RuntimeError):
            publish(dest,stop)
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
