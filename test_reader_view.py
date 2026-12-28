"""The registered reader must distinguish zero, missing and excluded."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from pathlib import Path

import numpy as np

from reader_view import read


class ViewTest(unittest.TestCase):
    def setUp(self):
        reader = MagicMock()
        self.array = np.array([[0., .3, 0.],[.6, .2, 0.]],"f")
        reader.shape = self.array.shape
        self.labels = dict(eligibility=np.array([[7,7,0],[1,3,7]],"u1"),
                           conservative=np.array([[255,0,0],[0,0,255]],"u1"),
                           model_input=np.full((2,3),255,"u1"),
                           ct_center=np.zeros((2,3),"u1"))
        reader.companions = self.labels
        reader.__getitem__.side_effect = self.array.__getitem__
        self.reader = reader
        source = MagicMock()
        source.open.return_value.__enter__.return_value = reader
        self.view = SimpleNamespace(images={"map":SimpleNamespace(source=source)})

    def test_strict_and_broad(self):
        f = read(self.view,"map",(0,0),(2,3))
        np.testing.assert_array_equal(f["probability"],[[0.,np.nan,np.nan],[np.nan,np.nan,0.]])
        g = read(self.view,"map",(0,1),(2,2),conservative=False)
        np.testing.assert_array_equal(g["probability"],np.array([[.3,np.nan],[.2,0.]],"f"))
        self.assertEqual(self.array[0,1],np.float32(.3))

    def test_out_of_bounds(self):
        for start,size in [((0,2),(1,2)),((0.,0),(1,1)),((-1,0),(1,1)),((0,0),(0,1)),
                           ((2,0),(1,1)),((0,0),(1,1.3)),((0,0),(1,))]:
            with self.assertRaises(ValueError):
                read(self.view,"map",start,size)
        self.reader.__getitem__.assert_not_called()

    def test_support(self):
        for name,value in (("conservative",1),("model_input",0),("eligibility",5)):
            self.labels[name][0,0] = value
            with self.assertRaises(ValueError):
                read(self.view,"map",(0,0),(2,3))
            self.labels[name][0,0] = 7 if name=="eligibility" else 255
        self.array[0,2] = .5
        with self.assertRaises(ValueError):
            read(self.view,"map",(0,0),(2,3))


    def test_attach_first_crop_uses_context(self):
        from reader_view import attach_chart
        with patch("read_chart.read_chart") as get, patch("reader_view._attach"):
            for options,expected in (({},False),({"basic":True},True)):
                attach_chart(None,Path.cwd(),"restored",(1,2),**options)
                get.assert_called_with(Path.cwd().resolve(),(1,2),(128,128),basic=expected)

    def test_chart_support_is_distinct(self):
        from reader_view import read_chart_crop, verify_chart

        self.labels = dict(valid=np.array([[255,255,0],[255,255,255]],"u1"),
                           context=np.array([[255,0,0],[0,0,255]],"u1"),
                           bend=np.array([[0,1,0],[0,3,0]],"u1"),
                           ct_center=np.arange(6,dtype="u1").reshape(2,3))
        self.reader.companions = self.labels
        a = read_chart_crop(self.view,"map",(0,0),(2,3))
        b = read_chart_crop(self.view,"map",(0,0),(2,3),basic=True)
        np.testing.assert_array_equal(a["probability"],[[0.,np.nan,np.nan],[np.nan,np.nan,0.]])
        for result in (a,b):
            for key in ("valid","context"):
                self.assertFalse(np.shares_memory(result["selected"],result[key]))
        self.assertTrue(b["valid"][0,1])
        self.assertEqual(b["center"][0,2],2)
        self.assertEqual(b["probability"][0,1],np.float32(.3))
        self.assertFalse(b["selected"][0,2])
        verify_chart(self.view,"map",dict(start_yx=(0,0),**b))
        verify_chart(self.view,"map",dict(start_yx=(0,0),**a))
        bad = dict(start_yx=(0,0),**a)
        bad["selected"] = ~a["selected"]
        with self.assertRaisesRegex(ValueError,"selected"):
            verify_chart(self.view,"map",bad)
        self.labels["context"][0,1]=255
        with self.assertRaisesRegex(ValueError,"chart mask"):
            read_chart_crop(self.view,"map",(0,0),(2,3))
        self.labels["context"][0,1]=0
        self.labels["valid"][0,2]=7
        with self.assertRaisesRegex(ValueError,"chart mask"):
            read_chart_crop(self.view,"map",(0,0),(2,3))


if __name__=="__main__":
    unittest.main()
