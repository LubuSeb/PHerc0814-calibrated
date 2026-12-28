from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import check_matched as check


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = check.load_reference()

    def report(self, mode="analytic", inference=True):
        report = deepcopy(self.ref[mode])
        for r in report["rows"]:
            if inference:
                r["cache_hits"] = {"archive": 0, "native": len(r["windows"])}
            else:
                report["predictor"] = None
                for name in ("fields", "common", "delivery"):
                    r.pop(name)
                for w in r["windows"]:
                    w.pop("scores")
        return report

    def test_exact_counts(self):
        r = check.recount(self.ref)
        self.assertEqual([[x[k] for k in ("earlier","archive","rounded","native","delivered")] for x in r],
                         [[0,316,319,3723,3723],[0,26575,26570,36779,36779]])

    def test_reports(self):
        for kind in ("analytic", "renderer"):
            self.assertEqual(check.verify(self.report(kind), self.ref), (378,756))
            self.assertEqual(check.verify(self.report(kind,False), self.ref), (378,0))

    def test_change_input(self):
        t = self.report("renderer")
        t["rows"][1]["windows"][31]["inputs"]["archive"] = "0"*64
        with self.assertRaisesRegex(ValueError, "input differs"):
            check.verify(t, self.ref)

    def test_missing_and_reordered(self):
        a,b,c = self.report(),self.report(),self.report()
        a["rows"].pop()
        b["rows"].reverse()
        c["rows"][1]["windows"].pop()
        for r in (a,b,c):
            with self.assertRaises(ValueError):
                check.verify(r, self.ref)

    def test_cannot_relabel_renderer(self):
        t = self.report("renderer")
        t["knot_precision"] = "analytic"
        with self.assertRaises(ValueError):
            check.verify(t, self.ref)

    def test_check_model(self):
        q = self.report()
        q["predictor"]["weights"] = check.SHA256
        q["predictor"]["torch"] = "alternative CPU build"
        self.assertEqual(check.verify(q, self.ref), (378,756))
        q["predictor"]["clip"] = 255
        with self.assertRaisesRegex(ValueError, "recipe"):
            check.verify(q, self.ref)
        q["predictor"]["weights"] = "0"*64
        with self.assertRaisesRegex(ValueError, "weights"):
            check.verify(q, self.ref)

    def test_changed_projection_or_window(self):
        for k in ("delivery", "fields", "scores"):
            t = self.report()
            r = t["rows"][0]
            if k=="delivery":
                r[k]["decision_pixels_changed"] += 1
            if k=="fields":
                r[k]["native"]["active"] += 1
            if k=="scores":
                r["windows"][22][k]["archive"] = "f"*64
            with self.assertRaisesRegex(ValueError, "input pairs match"):
                check.verify(t, self.ref)

    def test_no_delivery(self):
        t = self.report()
        for r in t["rows"]:
            r.pop("delivery")
        self.assertEqual(check.verify(t,self.ref),(378,756))

    def test_tile_values(self):
        p = np.zeros((256,256),dtype=np.float32)
        h = check.sha(p.tobytes())
        info = dict(sid="test",mode="native",start=[5,17],pixels="p",recipe={"a":1},scores=h)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root/"native-5-17.npz"
            np.savez(f,info=json.dumps(info),scores=p)
            args = root,"native",[5,17],"p",h,{"a":1},"test"
            check.tile(*args)
            p[5,3]=.1
            np.savez(f,info=json.dumps(info),scores=p)
            with self.assertRaisesRegex(ValueError,"score array"):
                check.tile(*args)
            with self.assertRaisesRegex(ValueError,"metadata"):
                check.tile(*args[:-1],"changed")

    def test_mixed_cache(self):
        t = self.report("renderer")
        t["rows"][0]["cache_hits"]["native"] = 183
        with self.assertRaisesRegex(ValueError, "cache counts"):
            check.verify(t, self.ref)
        with self.assertRaisesRegex(ValueError,"requires a prediction report"):
            check.verify(self.report(inference=False), self.ref, Path("."))

    def test_rounded_path(self):
        with patch.object(check, "tile") as call:
            check.verify(self.report("renderer"), self.ref, Path("."))
            self.assertEqual(call.call_count,756)
            self.assertEqual({q.args[1] for q in call.call_args_list},{"rounded","native"})


if __name__ == "__main__":
    unittest.main()
