import json
import unittest

import numpy as np

from sampling_followup import chart, contrasts, evaluate, verify


def example():
    test = np.zeros((3,128,128),bool)
    test[0,:,:64] = True
    test[1,:,64:] = True
    xy = np.array([[256,256],[256,384],[640,640]])
    return dict(labels=test,native=np.full(test.shape,.5,"f4"),
                smooth=test.astype("f4"),antialias=(~test).astype("f4"),
                origin=xy,group=xy//512*512,include=np.ones(3,bool),
                strict=np.array([True,True,False]))


class FollowupTests(unittest.TestCase):
    def test_exact(self):
        r = chart(example())
        scores = r["primary"]["pooled"]["scores"]
        self.assertAlmostEqual(scores["native"]["ap"],1/3)
        self.assertEqual(scores["native"]["auc"],.5)
        self.assertEqual(scores["native"]["tp"],128**2)
        self.assertEqual(scores["native"]["fp"],2*128**2)
        self.assertEqual(scores["smooth"]["ap"],1)
        self.assertEqual(scores["smooth"]["auc"],1)
        self.assertEqual(scores["smooth"]["fp"],0)
        self.assertEqual(scores["antialias"]["auc"],0)
        self.assertEqual(r["validation640"]["pooled"]["scores"]["native"]["ap"],.5)
        self.assertEqual(r["primary"]["per_core"]["smooth-native"],
                         dict(higher=2,lower=0,tied=0,undefined=1))
        self.assertIsNone(r["groups"][0]["omit"]["change"]["smooth-native"]["ap"])

    def test_undefined(self):
        d = example()
        d["labels"][:] = True
        d["strict"][:] = False
        r = chart(d)
        self.assertIsNone(r["validation640"]["pooled"])
        self.assertIsNone(r["primary"]["pooled"]["scores"]["native"]["ap"])
        self.assertEqual(r["primary"]["per_core"]["smooth-native"]["undefined"],3)
        c = contrasts(dict(a=None,b=.1,c=-.5,d=.4))
        self.assertEqual(c["defined"],3)
        self.assertAlmostEqual(c["mean"],0.)
        self.assertAlmostEqual(c["omit_chart"]["c"],.25)

    def test_reversals(self):
        names = ["0139-a","0139-b","1667-a","1667-b","1667-c","1667-d","1667-e"]
        data = {n:example() for n in names}
        a = evaluate(names,data.get)
        self.assertTrue(a["summary"]["sign_check"]["meets_rule"])
        json.dumps(a,allow_nan=False)
        for k in names[:2]:
            d = data[k]
            d["native"],d["smooth"] = d["smooth"],d["native"]
        b = evaluate(names,data.get)["summary"]
        self.assertGreater(b["comparisons"]["primary"]["smooth-native"]["ap"]["mean"],0)
        self.assertFalse(b["sign_check"]["both_scroll_means_positive"])
        self.assertTrue(b["sign_check"]["every_omit_chart_positive"])
        self.assertFalse(b["sign_check"]["meets_rule"])
        for k in names[1:]:
            data[k]["smooth"] = data[k]["native"].copy()
        data[names[0]] = example()
        data[names[2]] = example()
        data[names[2]]["labels"][:] = False
        b = evaluate(names,data.get)["summary"]
        self.assertFalse(b["sign_check"]["every_omit_chart_positive"])

    def test_reject(self):
        for key,val in (("native",np.nan),("smooth",1.01),("antialias",np.inf),
                        ("origin",1),("origin",0),("group",512),("include",False)):
            data = example()
            data[key][:] = val
            with self.assertRaises(ValueError):
                verify(data)
        for key in ("labels","strict","smooth"):
            d = example()
            d[key] = d[key].astype(np.float64)
            with self.assertRaises(ValueError):
                verify(d)


if __name__=="__main__":
    unittest.main()
