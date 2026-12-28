"""Numerical and provenance checks for the explicit local reference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import chart_key as c
from restore import sha


class Reference(unittest.TestCase):
    def test_strict_gate_and_pairs(self):
        n = np.array([7372,7373,7372,7373] * 51)
        other = np.array([7373,7373,7372,7372] * 51)
        rc = np.arange(len(n)*2).reshape(-1, 2)
        out = c.summarize(n, rc, np.ones_like(n))
        self.assertEqual(out["first"], [2,3])
        self.assertEqual(out["rank"], 2)
        self.assertEqual(out["passing_first_200"], 100)
        self.assertEqual(out["ambiguous_first_200"], 100)
        self.assertEqual(c.paired(n, other), dict(both=50, historical_only=50, fresh_only=50, neither=50))
        n[:200] = 7372
        out = c.summarize(n, rc)
        self.assertIsNone(out["first"])
        self.assertEqual(out["passing"], 2)
        self.assertIsNone(out["active"])

    def test_integral(self):
        a = np.random.default_rng(17).integers(0, 3, size=(500, 500)) > 1
        p = np.array([[0,0],[116,116],[16,8],[36,100]])
        self.assertEqual(c.counts(a, p).tolist(), [int(c.portion(a, q).sum()) for q in p])
        with self.assertRaises(ValueError):
            c.counts(a, np.array([[117,116]]))

    def test_box_centroid(self):
        # Four samples at offsets -2, -1, 0, 1 have a center at -0.5.
        data = np.add.outer(np.arange(128), np.arange(109)).astype(np.uint8)
        y,x = np.array([14.25,28.,81.3]), np.array([29.,57.7])
        z = c.filtered(data, [y, x])
        np.testing.assert_allclose(z * 255, y[:, None] + x - 1, atol=3e-5, rtol=0)
        np.testing.assert_allclose(c.filtered(data, [y+.5,x+.5]) * 255,
                                   y[:,None]+x, atol=3e-5, rtol=0)

    def test_support_footprint(self):
        # Perturb one source at a time. An unsupported contributor, even
        # in the smaller-weight neighbor, must invalidate that output.
        positions = [np.array([0.,.125,2.,2.875,5.,6.]),np.array([1.,2.,2.25,4.,7.])]
        for y in range(7):
            for x in range(8):
                bad = np.zeros((7,8), np.uint8)
                bad[y,x] = 255
                expected = c.filtered(bad, positions) == 0
                np.testing.assert_array_equal(c.covered(bad == 0, positions), expected)

    def test_stripes(self):
        rng = np.random.default_rng(92)
        a = rng.integers(0, 256, size=(817,839), dtype=np.uint8)
        pos = [(np.arange(n)+.5)*(m/n)-.5 for m,n in zip(a.shape,[209,215])]
        expected = ndi.map_coordinates(ndi.uniform_filter(a.astype(np.float32)/255, (4,4)),
                                       np.meshgrid(*pos, indexing="ij"), order=1, mode="nearest")
        np.testing.assert_array_equal(c.filtered(a,pos), expected)
        support = a != 0
        expected = ndi.map_coordinates(ndi.uniform_filter((~support).astype(float), (4,4)),
                                       np.meshgrid(*pos, indexing="ij"), order=1, mode="nearest") == 0
        np.testing.assert_array_equal(c.covered(support, pos), expected)

    def test_phase_and_resolution(self):
        axes = [dict(nearest=np.zeros(k), original=np.zeros(m), fractional=np.arange(k)*3.9)
                for k, m in [(30,117), (50,195)]]
        for j,q in enumerate(c.coordinates(axes, (117,195))):
            np.testing.assert_allclose(q, (np.arange(len(q))+.5)*3.9-.5)
            aligned = c.coordinates(axes, (117,195), True)[j]
            np.testing.assert_allclose(aligned, axes[j]["fractional"]+.5)
        with self.assertRaises(ValueError):
            c.coordinates(axes, (118,195))
        with self.assertRaises(ValueError):
            c.footprint(np.array([0.,6.5]), 7)

    def test_mixed_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b = b"{}"
            for name in ("registration.json", "score.tif", "context.tif", "mask.tif"):
                (root/name).write_bytes(b)
            with self.assertRaisesRegex(ValueError, "complete"):
                c.inputs(root, "s", dict(registration=sha(b)))
            (root/"complete.json").write_bytes(b)
            with self.assertRaisesRegex(ValueError, "registration"):
                c.inputs(root, "s", dict(registration="0"*64))

    def test_receipt_collision(self):
        row = dict(after=[1,2], after_blocks={"scan":[]})
        import replay_bridge
        plan = dict(snapshot=replay_bridge.EXPECTED, rows=dict(s=dict(blocks="after")), extra=dict(scan=dict(index=dict(one="new"), pixels={})))
        meta = dict(scans=dict(scan=dict(index=dict(one="old"),pixels={})))
        with patch.object(c, "manifest", return_value=plan), \
             patch.object(c, "evaluate", return_value=([1,2],None,{})):
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                c.change_reference(None,None,None,row,"s",None,meta)
        self.assertEqual(meta["scans"]["scan"]["index"]["one"], "old")

    def test_mask_and_numerical_edge(self):
        n = 384
        x = np.arange(n*n,dtype=np.float32).reshape(n,n)
        y = 1 - x
        mask = np.ones_like(x, bool)
        y[:32] = np.nan
        y[-32:] = np.nan
        mask[128,129] = False
        y[128,129] = np.nan
        r = c.comparison(x, y, mask)
        self.assertAlmostEqual(r["pearson"], -1.)
        self.assertEqual(r["samples"], 320*320-1)
        self.assertIsNone(c.comparison(x, np.ones_like(x), mask)["pearson"])
        self.assertEqual(c.comparison(x, y, ~np.ones_like(mask)), dict(samples=0, pearson=None))
        mask[128,129] = True
        with self.assertRaises(ValueError):
            c.comparison(x, y, mask)
