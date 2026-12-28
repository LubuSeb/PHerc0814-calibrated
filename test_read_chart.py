"""Small independent crop tests. No model, source volume or actual prediction files."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import canonical
import chart_export as ce
import chart_geometry as cg
import read_chart as rc
from windows import stamp


def engine():
    return dict(model=canonical.SHA256, villa=canonical.VILLA, steps=[23,85],
                dtype="float32", batch=1, tile=256, stride=128, clip=200,
                order="forward after flip", grid="append last start", post="cpu",
                device="cpu", threads=1, torch="fixture", numpy=np.__version__,
                code={k:canonical.file_hash(ce.HERE/k) for k in (
                    "canonical.py","chart_scores.py","chart_geometry.py")})


class Registration(unittest.TestCase):
    def test_six_real_frames(self):
        manifest = rc.verified_manifest()
        self.assertEqual(len(manifest), 6)
        for sid, spec in manifest.items():
            ref = ce.reference(sid)
            doc = ce.registration(sid, ref["shape"])
            k = float(np.float32(2.399/187.24))
            rows, cols = spec["grid_rc"]
            height, width = ref["shape"]
            self.assertEqual([height, width], [round(rows/k), round(cols/k)])
            origin = [float(np.float32(n/(2*k))) - (b-1)/2
                      for n,b in ((cols,width), (rows,height))]
            affine = np.array(doc["pixel_to_uv"])
            for col,row in ((0,0), (279,83), (width-1,height-1)):
                expected = (np.array([col,row])+origin)*k*187.24/2.399
                np.testing.assert_allclose(affine @ [col,row,1], expected, atol=1e-10, rtol=0)


class ChartCrop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name) / "moved chart"
        cls.sid = "20260226110425"
        knots = [7,9]
        shape = [round(n/cg.PITCH) for n in knots]
        height, width = shape
        y,x = np.indices(shape)
        field = ((79*y+37*x+11)%251).astype("f")/250
        field[260,271] = 0
        src = ((5*y+7*x)%251+1).astype("u1")
        live = np.ones(shape, bool)
        live[95,95] = False
        src[~live] = 0
        mesh = np.ones(shape, bool)
        bend = np.zeros(shape,"u1")
        bend[509,661] = 3
        xs = cg.starts(width)

        def rows():
            for top in cg.starts(height):
                p = np.stack([field[top:top+256,left:left+256] for left in xs])
                yield top,xs,p,live[top:top+256],src[top:top+256]

        num,den,signal,center = ce.blend(shape,rows())
        prob,valid,context,counts = ce.screen(num,den,signal,mesh,bend)
        cls.expected = prob,valid,context,center,bend
        ref = cg.summarize(mesh,bend)
        blocks = ([109,*shape], ["a"*64])
        # Only the geometry table, shape and external render pins use fixture data.
        for change in (patch.object(ce, "verified_manifest", return_value={cls.sid:{"grid_rc":knots}}),
                       patch.object(ce, "reference", return_value=ref),
                       patch.object(ce, "pins", return_value=blocks)):
            change.start()
            cls.addClassCleanup(change.stop)
        record = ce.registration(cls.sid,shape)
        job = ce.job_record(cls.sid,blocks,engine())
        cls.complete = dict(job=stamp(job), windows=counts["windows"], absent_zero_blocks=0,
                            rows={str(y):"f"*64 for y in cg.starts(height)})
        record.update(format="PHerc0814 chart 1", job=job, receipt=stamp(cls.complete),
                      assembly=canonical.file_hash(ce.__file__),
                      blend=canonical.file_hash(ce.HERE/"assemble.py"), geometry=ref, counts=counts)
        ce.save(cls.folder,record,ce.images(*cls.expected))
        cls.record = record

    def test_boundary_and_zero(self):
        full,valid,context,center,bend = self.expected
        crop = rc.read_chart(self.folder, (88,90), (442,595))
        basic = rc.read_chart(self.folder, (88,90), (442,595), basic=True)
        box = np.s_[88:530,90:685]
        for c, selected in ((crop,context), (basic,valid)):
            np.testing.assert_array_equal(c["probability"],np.where(selected[box],full[box],np.nan))
            np.testing.assert_array_equal(c["center"],center[box])
            np.testing.assert_array_equal(c["bend"],bend[box])
            np.testing.assert_array_equal(c["context"],context[box])
            np.testing.assert_array_equal(c["valid"],valid[box])
            np.testing.assert_array_equal(c["selected"],selected[box])
            for key in ("valid","context"):
                self.assertFalse(np.shares_memory(c["selected"],c[key]))
            self.assertEqual(c["probability"][260-88,271-90],0)
            self.assertTrue(c["selected"][260-88,271-90])
            self.assertTrue(np.isnan(c["probability"][95-88,95-90]))
            self.assertFalse(c["selected"][95-88,95-90])
        self.assertTrue(np.isnan(crop["probability"][105-88,105-90]))
        self.assertTrue(np.isfinite(basic["probability"][105-88,105-90]))
        self.assertFalse(crop["selected"][509-88,661-90])
        self.assertTrue(basic["selected"][509-88,661-90])

    def test_last_window(self):
        h,w = self.expected[0].shape
        self.assertNotEqual((w-256)%128,0)
        self.assertNotEqual((h-256)%128,0)
        c = rc.read_chart(self.folder,(h-256,w-256),(256,256),basic=True)
        self.assertTrue(c["valid"].any())
        self.assertFalse(c["valid"][-1,-1])
        self.assertGreater(c["center"][-1,-1],0)
        self.assertTrue(np.isnan(c["probability"][-1,-1]))
        np.testing.assert_array_equal(c["center"],self.expected[3][-256:,-256:])

    def test_cli_and_affine(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)/"new parent"/"out.npz"
            args = [str(self.folder),"--start","210","242","--size","85","103","--save",str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                rc.main(args)
            with np.load(output,allow_pickle=False) as dat:
                self.assertEqual(dat["segment"].item(),self.sid)
                for k, expected in (("start_yx",[210,242]),("global_start_yx",[210,242]),
                                    ("origin_yx",[0,0]),("shape_yx",[85,103])):
                    self.assertTrue(np.issubdtype(dat[k].dtype, np.integer))
                    np.testing.assert_array_equal(dat[k],expected)
                np.testing.assert_allclose(dat["crop_pixel_to_uv"] @ [71,29,1],
                                           dat["raster_pixel_to_uv"] @ [242+71,210+29,1])
                self.assertEqual(dat["selection"].item(),"context")
                self.assertEqual(dat["registration_sha256"].item(),
                                 canonical.file_hash(self.folder/"registration.json"))
            for dest in (output,self.folder/"wrong.npz",Path(d)/"wrong.tif"):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    rc.main(args[:-1]+[str(dest)])
            self.assertFalse((self.folder/"wrong.npz").exists())

    def test_completion_receipt(self):
        path = self.folder/"complete.json"
        self.assertFalse(rc.read_chart(self.folder, (0,0), (1,1))["completion_checked"])
        try:
            path.write_text(json.dumps(self.complete),encoding="utf-8")
            self.assertTrue(rc.read_chart(self.folder, (0,0), (1,1))["completion_checked"])
            wrong = {**self.complete, "windows":self.complete["windows"]+1}
            path.write_text(json.dumps(wrong),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"completion receipt"):
                rc.read_chart(self.folder,(0,0),(1,1))
            # A matching stamp still needs the right row origins and window count.
            with self.assertRaisesRegex(ValueError,"completion receipt"):
                rc._check_completion(self.folder, {**self.record, "receipt":stamp(wrong)})
        finally:
            path.unlink(missing_ok=True)

    def test_invalid_bounds(self):
        for start,size in [((0,-1),(1,1)),((1.5,2),(1,1)),((0,0),(0,1)),
                           ((0,0),(True,True)),((1,False),(1,2)),((0,0),(1200,1)),((0,0),(1,1000))]:
            with self.assertRaises(ValueError):
                rc.read_chart(self.folder,start,size)

    def test_changed_metadata(self):
        changes = [("format","PHerc0814-registered-v1"),("offset_yx",[.5,.5]),
                   ("receipt","missing"),("assembly","e"*64),("center_plane",53)]
        for field,value in changes:
            with self.assertRaises(ValueError):
                rc.check_record({**self.record,field:value})
        for path,value in [(("job","blocks"),"f"*64),(("counts","supported"),123),
                           (("files","probability.tif","dtype"),"float64"),
                           (("job","engine","steps"),[24,86])]:
            doc = copy.deepcopy(self.record)
            current = doc
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] = value
            with self.assertRaises(ValueError):
                rc.check_record(doc)

    def test_stale_file_and_invalid_mask(self):
        p = self.folder/"context.tif"
        raw = p.read_bytes()
        header = self.folder/"registration.json"
        original = header.read_bytes()
        try:
            p.write_bytes(raw + b"x")
            with self.assertRaisesRegex(ValueError,"Map changed"):
                rc.read_chart(self.folder,(80,80))
            doc = copy.deepcopy(self.record)
            bad = self.expected[2].astype("u1") * 255
            bad[95,95] = 255
            doc["files"]["context.tif"] = ce.save_image(p,bad)
            header.write_text(json.dumps(doc),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"chart masks"):
                rc.read_chart(self.folder,(80,80))
        finally:
            header.write_bytes(original)
            p.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
