"""Network-free checks for field_spectrum.py. Run with the unmodified kit."""
import unittest

import numpy as np

from field_spectrum import ARCHIVE, Spectrum, band, cells, compare, remap, residual


class SpectrumTest(unittest.TestCase):
    def test_taper_support(self):
        def wave(h, w, k):
            return np.cos(np.pi*(np.arange(h)[:,None]+.5)*k/h) * np.ones((1,w))

        # In a 384 square, the first admitted index is 144. The taper can
        # move 142 up to 144. It cannot move 141 there.
        self.assertLess(abs(band(wave(384,384,141))).max(), 1.e-10)
        self.assertGreater(abs(band(wave(384,384,142))).max(), 1.)
        # 22 rows require k > floor(.32 * 22)+2 = 9 on at least one axis.
        for image in (wave(22,31,7), wave(22,31,7).T):
            self.assertLess(abs(band(image)).max(), 1.e-10)
        self.assertGreater(abs(band(wave(22,31,8))).max(), .1)

    def test_both_mesh_partitions(self):
        a,b = np.zeros((2,640,2))
        a[128+22:,0] = 1
        b[128+43+2:,0] = 1
        b[128+30-3:,1] = 1
        # The middle 21-row strip is too short. Rows, columns and shifts
        # refer to the central March crop, with the shift applied to May.
        rect = cells(a,b,(2,-3))
        self.assertEqual([(r.start,r.stop,c.start,c.stop) for r,c in rect],
                         [(0,22,0,30),(0,22,30,384),(43,384,0,30),(43,384,30,384)])

    def test_signed_and_archive_span(self):
        source = np.random.default_rng(42).standard_normal((640,640))
        a = band(source[128:512,128:512])
        out = compare([-a, -a, -a, a, -a, a])
        self.assertAlmostEqual(out["delta"], -2.)
        r = residual(dict.fromkeys(ARCHIVE,source), a)
        self.assertLess(np.linalg.norm(r)/np.linalg.norm(a), 1.e-10)
        with self.assertRaises(ValueError):
            compare([a,a,a,a,a,0*a])

    def test_affine_tangent_and_invalid_support(self):
        y,x = np.indices((10,10),dtype=float)
        xyz = np.stack((x+.2, y+.7, x*0+.35),axis=-1)
        i,j = np.indices((72,72),dtype=float)
        z = 2*i-3*j
        out = remap(xyz,[z])
        np.testing.assert_allclose(out[0], z[32:40,32:40], rtol=0, atol=1.e-10)
        with self.assertRaises(ValueError):
            remap(0*xyz,[z])
        with self.assertRaises(ValueError):
            remap(xyz*[.01,1,1],[z])

    def test_callback_uses_registered_may_pixels(self):
        v = Spectrum()
        rng = np.random.default_rng(42)
        images = {k:rng.integers(30,210,(640,640),dtype=np.uint8) for k in ("fresh", *ARCHIVE)}
        target = np.roll(images["fresh"], (1,-2), axis=(0,1))
        v("02", images, target, dict(start=v.lock["sites"]["02"]["start"],shift=[1,-2]))
        for metric in ("whole", "interior"):
            self.assertAlmostEqual(v.rows["02"]["fitted"][metric]["fresh"], 1.)
            self.assertLess(v.rows["02"]["zero"][metric]["fresh"], .9)

    def test_partial_and_changed_fit(self):
        v = Spectrum()
        v("04-alt1", None, None, {})
        with self.assertRaises(ValueError):
            v.report()
        rec = dict(start=v.lock["sites"]["01"]["start"],shift=[1,1])
        with self.assertRaises(ValueError):
            v("01", None, None, rec)


if __name__ == "__main__":
    unittest.main()
