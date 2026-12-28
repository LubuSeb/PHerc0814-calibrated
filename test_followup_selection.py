from itertools import product
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import followup_selection as frame


def tiles(a):
    rows = (a.shape[0] + 511) // 512
    cols = (a.shape[1] + 511) // 512
    table = np.zeros((rows, cols, 2), dtype="u8")
    grid = np.zeros((rows * 512, cols * 512), bool)
    grid[:a.shape[0], :a.shape[1]] = a
    blocks = grid.reshape(rows, 512, cols, 512).transpose(0, 2, 1, 3)
    table[~blocks.any((2, 3))] = frame.SENTINEL
    return SimpleNamespace(height=a.shape[0], width=a.shape[1], grid=table,
                           block=lambda i,j: blocks[i, j])


def brute(mask, width):
    off = (width - 128) // 2
    pts = []
    for y, x in product(range(0, mask.shape[0], 128), range(0, mask.shape[1], 128)):
        if y >= off and x >= off and y + 128 + off <= mask.shape[0] and x + 128 + off <= mask.shape[1]:
            if mask[y-off:y+128+off, x-off:x+128+off].all():
                pts.append([y, x])
    return pts


class TestFollowupSelection(unittest.TestCase):
    def test_partial_cells_and_absent_tiles(self):
        for shape in ((1024, 1024), (1541, 2130), (576, 1128), (256, 384), (37, 67)):
            a = np.ones(shape, bool)
            if shape[0] > 600:
                a[64, 128] = False
                a[512:1024, :512] = False
            t = tiles(a)
            small, info = frame.reduced(t)
            self.assertEqual(info["positions"], int(a.sum()))
            for n in (384, 512, 640):
                self.assertEqual(frame.cores(small, n), brute(a, n))

    def test_context_boundary(self):
        a = np.ones((1024, 1024), bool)
        a[63, 512] = False
        pts = frame.cores(frame.reduced(tiles(a))[0], 512)
        self.assertIn([256, 512], pts)
        a[64, 512] = False
        self.assertNotIn([256, 512], frame.cores(frame.reduced(tiles(a))[0], 512))

    def test_nonzero_padding_rejected(self):
        t = tiles(np.ones((720, 980), bool))
        t.block(1, 1)[511, 511] = True
        with self.assertRaises(ValueError):
            frame.reduced(t)

    def test_group_rank_and_halo(self):
        pts = [[y, x] for y in range(256, 3456, 128) for x in range(256, 6400, 128)]
        selected = frame.selection("test", pts)
        groups = sorted({(y//512, x//512) for y,x in pts})
        independent = sorted(groups, key=lambda a: hashlib.sha256(
                ("sampling-20261227/test/%i/%i" % a).encode()).digest())[:12]
        self.assertEqual(list(map(tuple, selected["selected_groups"])), independent)
        expected = [[y,x] for y,x in pts if (y//512,x//512) in independent]
        self.assertEqual(expected, selected["cores"])
        w = {(y-a,x-b) for y,x in expected for a,b in product((0,128),repeat=2)}
        raw = {(y//128+i,x//128+j) for y,x in w for i,j in product((-1,0,1,2),repeat=2)}
        self.assertEqual(selected["windows"], list(map(list,sorted(w))))
        self.assertEqual(selected["blocks"], list(map(list,sorted(raw))))

    def test_small_selection(self):
        picked = frame.selection("test", [[512, 512], [640, 640]])
        self.assertEqual(picked["selected_groups"], [[1,1]])
        self.assertEqual(len(picked["windows"]), 7)
        self.assertEqual(len(picked["blocks"]), 34)
        self.assertEqual(frame.selection("test", [])["cores"], [])

    def test_pins_and_role_limit(self):
        pins = json.loads(frame.pinned(frame.INFO, frame.PIN))
        self.assertEqual(len(pins), 7)
        for group in pins.values():
            self.assertEqual(set(group), {"validation", "supervision"})
        with patch.object(frame, "role_grid") as read:
            with self.assertRaises(ValueError):
                frame.compare("any", {}, {"inklabels": {}}, None, False)
            read.assert_not_called()

    def test_bad_plan_before_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(frame, "role_grid") as read:
            (Path(tmp) / "plan.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                frame.verify(tmp, tmp, True)
            read.assert_not_called()

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            frame.cores(np.ones((8, 8), bool), 320)


if __name__ == "__main__":
    unittest.main()
