"""Verify every attached row and fail on mismatched location, center or depth."""
import copy
import json
import unittest

import numpy as np

import line_depth as linked
import six_views as sv


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = linked.read()
        cls.page = sv.HERE / "Open-PHerc0814.html"
        html = cls.page.read_text(encoding="utf-8")
        cls.scenes = json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])

    def test_delivery(self):
        points = 0
        self.assertEqual(len(self.scenes),6)
        with np.load(sv.HERE/"evidence/six-views.npz") as samples:
            for scene in self.scenes:
                sid = scene["segment"]
                saved = scene["traces"]
                q = dict(scene)
                linked.attach(self.data,q)
                self.assertEqual(q["traces"],saved)
                yx = np.asarray(saved["address"])
                n = len(yx)
                points += n
                self.assertEqual(len(np.unique(yx,axis=0)),n)
                self.assertEqual(np.asarray(saved["samples"]).shape, (n,3,109))
                native = samples[sid+"-native"]
                y,x = (yx-scene["start"]).T
                np.testing.assert_array_equal(native[y,x],np.asarray(saved["samples"])[:,1,54])
                self.assertEqual(np.count_nonzero((y==192)&(x==192)),1)
        self.assertEqual(points,1543)

    def test_disturb(self):
        row = self.scenes[1]
        prefix = row["segment"]+"_"
        for key in ("fresh","nearest","cubic","bounds","previous","yx"):
            x = dict(self.data)
            x[prefix+key] = np.flip(x[prefix+key],axis=-1).copy()
            with self.assertRaises(ValueError):
                linked.verify(x)

    def test_wrong_address(self):
        row = copy.deepcopy(self.scenes[0])
        row["start"][0] += 1
        with self.assertRaises(ValueError):
            linked.attach(self.data,row)

    def test_bad_center(self):
        row = copy.deepcopy(self.scenes[0])
        row["samples"][0][0] ^= 1
        with self.assertRaisesRegex(ValueError,"center"):
            linked.attach(self.data,row)

    def test_invalid_depth(self):
        row = dict(self.scenes[1])
        q = dict(self.data)
        name = row["segment"]+"_bounds"
        q[name] = q[name].copy()
        q[name][7,1] -= 1
        with self.assertRaisesRegex(ValueError,"warning"):
            linked.attach(q,row)


if __name__ == "__main__":
    unittest.main()
