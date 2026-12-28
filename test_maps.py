"""Fast checks of registered crops. Only the CT reference is synthetic."""
import json
from unittest import TestCase, main, mock

import numpy as np
import tifffile

import test_replay
from assemble import export, save_image
from canonical import file_hash
from read_map import crop_transform, planned_crop, read_crop, _slice_tiff
from windows import MASKS, Plan, Source, stamp


class MapTest(TestCase):
    def setUp(self):
        f = test_replay.ReplayTest("test_round_trip")
        self.addCleanup(f.doCleanups)
        f.setUp()
        # A supported zero must survive and be distinguishable from a missing score.
        f.truth[135, 136] = 0
        for index in f.plan.windows:
            f.simulate(index)
        self.maps = f.root/"maps"
        export(f.bank, self.maps)
        self.f = f
        self.reg = self.maps/"registration.json"
        self.doc = json.loads(self.reg.read_bytes())
        self.plan = f.plan

    def crop(self, start=(131, 133), size=(89, 71), **options):
        with mock.patch.object(Source, "check_reference", autospec=True) as checked:
            data = read_crop(self.maps, self.f.root, self.f.proof, start, size, **options)
        checked.assert_called_once()
        return data

    def test_require_real_inputs(self):
        with self.assertRaisesRegex(ValueError, "62 input planes"):
            read_crop(self.maps, self.f.root, self.f.proof)

    def test_valid_zero(self):
        z = self.crop()
        self.assertEqual(z["probability"].shape, (89, 71))
        self.assertEqual(z["probability"][4,3], 0.)
        self.assertTrue(z["valid"][4,3])
        self.assertFalse(z["valid"][3,3])
        self.assertTrue(np.isnan(z["probability"][3,3]))
        self.assertEqual(z["center"][3,3], 0)
        self.assertEqual(z["center"][4,3], 5)
        self.assertEqual(z["valid"].sum(), 89*71-1)

    def test_raster_and_crop_coordinates(self):
        example = self.crop((131,157))
        np.testing.assert_array_equal(example["global_start_yx"], (7171,5533))
        np.testing.assert_allclose(example["crop_pixel_to_uv"][:,2],
                                   (5533.62335905,7171.64772099), atol=1e-8, rtol=0)
        for seg in MASKS:
            plan = Plan(seg, True)
            full = Plan(seg)
            self.assertTrue(np.array_equal(plan.offset, full.offset))
            scale = example["raster_pixel_to_uv"][0,0]
            m = np.c_[scale*np.eye(2), scale*full.offset[::-1]]
            local = crop_transform(m,plan.base)
            once = crop_transform(m,plan.base+[131,157])
            twice = crop_transform(local,[131,157])
            np.testing.assert_allclose(once,twice,rtol=0,atol=2e-12)
        skew = np.array([[2.,.5,20.],[-.25,4.,9.]])
        a = crop_transform(skew,[5,13])
        np.testing.assert_array_equal(a @ [2,3,1], skew @ [15,8,1])

    def test_tile_edges(self):
        for start,size in [((0,0),(384,384)),((119,116),(151,175)),
                           ((255,254),(129,130)),((383,383),(1,1))]:
            y,x = start
            h,w = size
            z = self.crop(start,size)
            part = np.s_[y:y+h,x:x+w]
            np.testing.assert_array_equal(z["valid"],tifffile.imread(self.maps/"mask.tif")[part]>0)
            for name in ("probability","score","coverage"):
                a = np.nan_to_num(z[name])
                b = tifffile.imread(self.maps/(name+".tif"))[part]
                np.testing.assert_array_equal(a,b)
        for start,size in [((-1,1),(3,3)),((383,0),(2,9)),((0,0),(0,128))]:
            with self.assertRaisesRegex(ValueError,"Outside raster"):
                self.crop(start,size)

    def test_conservative_context(self):
        mask = self.f.root/"context"
        mask.mkdir()
        t = self.plan.windows[-1]
        q = dict(registration_sha256=file_hash(self.reg),mask_sha256=MASKS[self.plan.segment],
                 segment=self.plan.segment,shape_yx=self.doc["shape_yx"],origin_yx=self.doc["origin_yx"],
                 example=True,slab=[-31,30],windows=[dict(index=t,yx=self.plan.starts[t].tolist())])
        q["mask"] = save_image(mask/"conservative.tif",np.zeros((384,384),"u1"))
        record = mask/"sensitivity.json"
        record.write_text(json.dumps(q))
        z = self.crop(sensitivity=mask)
        self.assertTrue(z["strict"].any())
        self.assertFalse(z["conservative"].any())
        q["windows"][0]["yx"][0] += 128
        record.write_text(json.dumps(q))
        with self.assertRaisesRegex(ValueError,"window mismatch"):
            self.crop(sensitivity=mask)
        q["windows"] = []
        record.write_text(json.dumps(q))
        with self.assertRaisesRegex(ValueError,"context mask"):
            self.crop(sensitivity=mask)

    def test_shifted_mask_needs_geometry(self):
        a,b = (131,133), (89,71)
        z = self.crop(a,b)
        used = z["valid"]
        self.assertEqual(used.sum(),89*71-1)
        other = np.roll(used,1,axis=1)
        self.assertFalse(np.array_equal(z["coverage"], planned_crop(self.plan,a,other)))
        for key in ("coverage","probability","score","mask","strict"):
            name = key+".tif"
            img = tifffile.imread(self.maps/name)
            img[128:256,128:256] = np.roll(img[128:256,128:256],1,axis=1)
            self.doc["files"][name] = save_image(self.maps/name,img)
        self.reg.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError,"geometry or CT"):
            self.crop(a,b)

    def test_self_consistent_wrong_job(self):
        for key,bad in (("input_planes",[22,84]),("checkpoint","0"*64),("weights","b"*64),
                        ("example",False),("example",1),("device","gpu"),("dtype","float16"),
                        ("villa","other"),("code",{})):
            with self.subTest(key=key):
                src = dict(self.doc["source"],**{key:bad})
                self.reg.write_text(json.dumps(dict(self.doc,source=src,job=stamp(src))))
                with self.assertRaisesRegex(ValueError,"Prediction provenance"):
                    self.crop()
        for key in ("raster","pixel_to_uv_order","transform"):
            with self.subTest(key=key):
                self.reg.write_text(json.dumps(dict(self.doc,**{key:"transposed"})))
                with self.assertRaisesRegex(ValueError,"Wrong map registration"):
                    self.crop()

    def test_mismatch_and_changed_tile(self):
        self.doc["pixel_to_uv"][0][2] += 1
        self.reg.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError,"Wrong map registration"):
            self.crop()
        with (self.maps/"score.tif").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError,"Map changed"):
            _slice_tiff(self.maps,self.doc,"score.tif",(0,0),(1,1))


if __name__=="__main__":
    main()
