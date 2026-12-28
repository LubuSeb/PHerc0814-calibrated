"""Small off-line regression cases for the two optional adoption paths."""
import json
import unittest

import numpy as np

import context as sensitivity
from restore import verified_manifest
from to_store import identify, require_insert
from windows import MASKS, Plan


class MappingTest(unittest.TestCase):
    def test_namespace(self):
        names = [entry["key"] for patch in verified_manifest().values()
                 for entry in patch["meshes"].values()]
        self.assertEqual(len(names), 12)
        derived = [identify(source) for source in names]
        self.assertEqual(len({n for n, _ in derived}), len(names))
        self.assertEqual(len({u for _, u in derived}), len(names))
        self.assertEqual(derived, [identify(k) for k in names])

    def test_successful_exit_can_still_skip(self):
        require_insert("1 ingested, 0 already in the store, 0 problems\n")
        for text in ("0 ingested, 1 already in the store, 0 problems",
                     "1 ingested, 0 already in the store, 1 problems", ""):
            with self.assertRaises(ValueError):
                require_insert(text)

    def test_fold_between_planes(self):
        # Both endpoints, and each integral plane, would pass the first case.
        a = np.array([1., 0., -1., 1., 1.])
        b = np.array([-1., 2., 0., -62., 64.])
        c = np.array([.24, 62., 962., 962., 1025.])
        np.testing.assert_allclose(sensitivity.minimum(a,b,c), [-.01, 0, 1, 2, 2])

    def test_flat_and_turn(self):
        pts = np.array([[[0.,0.,0.],[5.,0.,0.]], [[0.,5.,0.],[5.,5.,0.]]])
        unit = sensitivity.normals(pts)
        x = np.array([.3, .5])
        self.assertTrue(np.all(sensitivity.losses(pts, unit, x, x) == 0))
        w = np.array([[[-.6,0.,.8],[.6,0.,.8]], [[-.6,0.,.8],[.6,0.,.8]]])
        self.assertTrue(np.all(sensitivity.losses(pts, w, x, x) == 3))
        with self.assertRaises(ValueError):
            sensitivity.losses(pts, np.zeros_like(w), x, x)

    def test_missing_context(self):
        for segment in MASKS:
            plan = Plan(segment, True)
            base, summary = sensitivity.keep_mask(plan, {})
            self.assertEqual(summary["retained"], 128**2)
            for i in plan.windows:
                out, counts = sensitivity.keep_mask(plan, {i:1})
                self.assertFalse(out.any())
                self.assertEqual(counts["strict_exposed"], 128**2)
            seen = np.where(base, 7, 0).astype("u1")
            seen[200,200] = 0
            self.assertEqual(sensitivity.keep_mask(plan, {}, seen)[1]["retained"], 128**2-1)
            seen[200,200] = 1
            with self.assertRaises(ValueError):
                sensitivity.keep_mask(plan, {}, seen)
            with self.assertRaises(ValueError):
                sensitivity.keep_mask(plan, {}, np.roll(np.where(base, 7, 0), 1, axis=1))

    def test_moved_pixel_origin(self):
        # Use the same synthetic prediction fixture as the blending tests.
        from test_replay import ReplayTest
        from assemble import export
        example = ReplayTest()
        example.setUp()
        self.addCleanup(example.doCleanups)
        for i in example.plan.windows:
            example.simulate(i)
        dest = example.root/"example-map"
        export(example.bank,dest)
        sensitivity.validate(dest)
        reg = dest/"registration.json"
        info = json.loads(reg.read_bytes())
        info["pixel_to_uv"][0][2] += 1
        reg.write_text(json.dumps(info),encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "transform"):
            sensitivity.validate(dest)


if __name__=="__main__":
    unittest.main()
