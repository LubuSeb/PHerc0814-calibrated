"""Network-free checks for the two-scan comparison."""
import copy
import unittest

import numpy as np

from detail import BORDER, CENTER, HIGH, LOW, coefficients, cosine, fit, score
from detail_gallery import check, display, verify, views
from field_checks import SHIFTS, match, may_stencils, span, summarize, waves
from grid_check import regrid
from mismatch import register
from raw_control import measure
from restore import sha


class FieldChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1337)
        cls.a = rng.integers(30, 210, (640, 640), dtype=np.uint8)
        cls.b = 250. - cls.a
        cls.shift = (3, -2)
        cls.t = np.roll(cls.a, cls.shift, axis=(0, 1))

    def test_signed_agreement(self):
        v = coefficients(self.a, CENTER, HIGH)
        self.assertAlmostEqual(cosine(v, v), 1)
        self.assertAlmostEqual(cosine(v, -v), -1)
        self.assertAlmostEqual(cosine(v, v * 1j), 0)
        self.assertFalse((HIGH & LOW).any())
        u = waves(self.a)
        z = match(u, waves(self.b), waves(self.t, self.shift))
        self.assertAlmostEqual(z["delta"], 2)

    def test_undefined(self):
        v = coefficients(self.a, CENTER, HIGH)
        for x in (np.zeros_like(v), v * np.nan):
            with self.assertRaises(ValueError):
                cosine(v, x)
        with self.assertRaises(ValueError):
            coefficients(self.a[:500], CENTER, HIGH)
        with self.assertRaises(ValueError):
            display(self.a.astype(float) + 230)

    def test_no_center_leakage(self):
        self.assertEqual(fit(self.a, self.t), self.shift)
        changed = self.t.copy()
        changed[96:544, 96:544] = 0
        self.assertEqual(fit(self.a, changed), self.shift)
        mask = np.zeros_like(self.a, dtype=bool)
        for y, x in BORDER:
            mask[y-4:y+68, x-4:x+68] = True
        self.assertFalse(mask[128-4:512+4, 128-4:512+4].any())
        self.assertEqual(len(BORDER), 28)
        self.assertEqual(len(CENTER), 36)

    def test_boundary_and_full_search(self):
        s = (-4, 4)
        other = np.roll(self.a, s, axis=(0, 1))
        self.assertEqual(fit(self.a, other), s)
        table = register(["a"], {"a": coefficients(self.a, BORDER, LOW)}, {"a": other})
        self.assertEqual(table["a", "a"], s)

    def test_display_reconstructs_same_tiles(self):
        _, signal = views(self.a, (0, 0))
        _, other = views(self.t, self.shift)
        self.assertEqual(signal.shape, (384, 384))
        np.testing.assert_array_equal(signal, other)
        v = coefficients(self.a, CENTER, HIGH)
        self.assertAlmostEqual(np.linalg.norm(signal) / np.linalg.norm(v), 1)

    def test_native_control_has_no_extra_alignment(self):
        y, x = self.shift
        a = dict(fresh=self.a, cubic=self.b)
        out = measure(a, [self.t[128:512, 128:512], self.t[128+y:512+y, 128+x:512+x]])
        self.assertAlmostEqual(out["fit"]["delta"], 2)
        self.assertEqual(out["zero"]["native"], score(a, self.t, (0, 0))["fresh"])
        self.assertLess(out["zero"]["native"], .9)

    def test_changed_support_and_record(self):
        arrays = dict(fresh=self.a, cubic=self.a.astype(float), direct=self.a.astype(float),
                      target=self.t, shift=np.array(self.shift))
        inputs = {k: arrays[k] for k in ("fresh", "direct", "cubic")}
        controls = dict(zero=score(inputs, self.t, (0, 0)), fitted=score(inputs, self.t, self.shift))
        pin = dict(controls=controls, center=sha(self.a.tobytes()), shift=list(self.shift),
                   id="test", origin=[0, 0])
        rec = dict(id="test", origin=[0, 0], shift=list(self.shift), **copy.deepcopy(controls))
        hashes = {k: sha(display(v).tobytes()) for k, v in arrays.items() if k != "shift"}
        verify(arrays, pin, hashes)
        check(rec, pin)
        for updates in (dict(origin=[0, 1]), dict(shift=[-2, 3]), dict(fitted={"direct": .1})):
            with self.assertRaises(ValueError):
                check({**rec, **updates}, pin)
        rec["zero"]["direct"] += .001
        with self.assertRaises(ValueError):
            check(rec, pin)
        for name in ("fresh", "direct", "target", "cubic"):
            v = arrays[name].copy()
            v[100, 100] += 1
            with self.assertRaises(ValueError):
                verify({**arrays, name: v}, pin, hashes)
        with self.assertRaises(ValueError):
            verify({**arrays, "shift": np.array([3, 2])}, pin, hashes)
        with self.assertRaises(ValueError):
            verify(inputs, pin, hashes)

    def test_half_pixel_with_translation(self):
        y, x = np.indices((4, 6), dtype="f")
        first = np.stack((x, y, x+y), axis=-1)
        v, u = np.indices((8, 12), dtype="f")
        x, y = np.clip(u/2-.25, 0, 5), np.clip(v/2-.25, 0, 3)
        second = np.stack((x+10, y+5, x+y+20), axis=-1)
        transform = np.eye(4)
        transform[:3, 3] = 10, 5, 20
        self.assertEqual(regrid(first, second, transform)["max_um"], 0)
        self.assertGreater(regrid(first, second, transform, False)["max_um"], .5)
        first[1, 2] = -1
        self.assertGreater(regrid(first, second, transform)["support_mismatch"], 0)

    def test_repeated_columns_and_unbalanced_design(self):
        x = np.arange(27, dtype=float)
        self.assertEqual(span([x, x, -x]).shape[1], 1)
        with self.assertRaises(ValueError):
            summarize({})
        self.assertEqual(len(set(SHIFTS)), 20)


class MayStencilTest(unittest.TestCase):
    def setUp(self):
        self.target = np.full((640, 640, 3), 30.0)
        self.target[108:532, 108:532] = 400.0
        self.normal = np.zeros_like(self.target)
        self.normal[..., 2] = 1

    def check(self):
        return may_stencils(self.target, self.normal, BORDER, CENTER, SHIFTS)

    def test_duplicates_and_bounds(self):
        result = self.check()
        self.assertEqual(result["collar_targets"], 131328)
        self.assertEqual(result["collar_ct"], 8)
        self.assertEqual(result["envelope"], 424**2)
        self.assertEqual(result["voxels"], {k:dict(count=8, overlap=0) for k in ("0", "-0.5", "0.5")})

    def test_shared_upper_corner(self):
        # The top-left corner of the maximally shifted first fit tile.
        self.target[4, 92] = 100
        # The extreme scored displacement. Only (101, 101, 101) is shared.
        # It has zero interpolation weight in the perimeter sample.
        self.target[108, 108] = 101
        with self.assertRaisesRegex(ValueError, "offset 0: 1$"):
            self.check()

    def test_one_slab_only(self):
        self.target[635, 547] = 100
        for z, step in [(102.25, "-0.5"), (98.75, "0.5")]:
            with self.subTest(step=step):
                self.target[531, 531] = (101, 101, z)
                with self.assertRaisesRegex(ValueError, f"offset {step}: 1$"):
                    self.check()

    def test_no_axis_wrap(self):
        for coord in [-1, 65535, np.nan, np.inf]:
            with self.subTest(coord=coord):
                self.target[4, 92, 0] = coord
                with self.assertRaisesRegex(ValueError, "Invalid May L1 XYZ"):
                    self.check()

    def test_wrong_layout(self):
        with self.assertRaisesRegex(ValueError, "regions"):
            may_stencils(self.target, self.normal, BORDER, CENTER, [(0, 0)])
        with self.assertRaisesRegex(ValueError, "Expected 640"):
            may_stencils(self.target[:-1], self.normal, BORDER, CENTER, SHIFTS)


if __name__ == "__main__":
    unittest.main()
