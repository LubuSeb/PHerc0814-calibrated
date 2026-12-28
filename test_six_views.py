"""Trace lookup and internal agreement in all six real CT examples."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import six_views as sv
import archive_center as ac


class Linked(unittest.TestCase):
    def test_in_frame(self):
        sections = sv.read_reference()
        sums = np.zeros(4)
        counts = np.zeros(2,dtype=int)
        before = after = 0
        with np.load(sv.HERE/"evidence/six-views.npz") as parts, \
                np.load(sv.HERE/"evidence/residuals.npz") as aux:
            for sid,rec in sections.items():
                sample = sv.inputs(sid,rec,parts)
                sv.error_images(sample,rec,aux[sid])
                f = sv.scene(sid,rec,sample)
                before += rec["marks"]
                after += len(f["marks"][0])
                for line,end in zip(f["marks"],(223,383)):
                    self.assertTrue(np.all(np.asarray(line)>=0))
                    self.assertTrue(np.all(np.asarray(line)<=end))
                for k,frame in enumerate(("archive","native","xy")):
                    x,y = np.floor(np.array(f["marks"][0 if frame=="xy" else 1])+.5).astype(int).T
                    np.testing.assert_array_equal(sample[frame][y,x],f["samples"][k])
                counts += [f["n"],f["between"]]
                sums += [f["n"]*f["old"],f["n"]*f["native"],
                         f["between"]*f["between_old"],f["between"]*f["between_native"]]
        self.assertEqual((before,after),(1549,1543))
        self.assertEqual(tuple(counts),(884736,223496))
        np.testing.assert_array_equal(np.round(sums/counts.repeat(2),3),[3.161,.250,4.098,.249])

    def test_changed_pixel(self):
        sid,rec = next(iter(sv.read_reference().items()))
        with np.load(sv.HERE/"evidence/six-views.npz") as data:
            a = {x:data[sid+"-"+x] for x in ("native","local","xy","markers")}
        a["native"][0,0] ^= 1
        with self.assertRaisesRegex(ValueError,"Wrong data"):
            sv.inputs(sid,rec,{sid+"-"+key:v for key,v in a.items()})

    def test_mask_and_zero(self):
        a = np.array([[0,25],[0,9]], dtype="u1")
        mask = np.array([[3,3],[0,3]], dtype="u1")
        ref = dict(plane=sv.sha(a.tobytes()),bits=sv.sha(mask.tobytes()),
                   shape=[109,2,2],complete=3,occupied=3)
        with patch.object(ac,"reference",return_value=ref), tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.savez(folder/"p.npz",segment="example",plane=a,support=mask)
            p,m = ac.load(folder/"p.npz","example")
            self.assertTupleEqual((p[0,0],m[0,0],p[1,0],m[1,0]),(0,3,0,0))
            with self.assertRaisesRegex(ValueError,"this segment"):
                ac.load(folder/"p.npz","other")
            for damaged in (mask.T.copy(),np.zeros_like(mask)):
                with self.assertRaisesRegex(ValueError,"differs"):
                    ac.checked("example",a,damaged)
        with self.assertRaisesRegex(ValueError,"continuous"):
            sv.display_points(np.full((2,250,2),224))


if __name__=="__main__":
    unittest.main()
