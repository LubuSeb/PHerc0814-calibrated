"""Scanner addressing tests. No source download or native dependencies."""
import unittest
from unittest.mock import patch

import numpy as np

from coordinates import axis, geometry, positions, coarse_address, locate, reader
from windows import Plan


class AddressTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((4,5))
        self.grid = np.stack((2*x+1, 3*y, 8+y*x),axis=-1).astype("f")

    def test_patch_and_hole(self):
        args = (self.grid, (12,2), (143,213), (.4,.2))
        knot, cell, valid = geometry(*args)
        xyz = positions(self.grid, knot, cell, valid)
        self.assertTrue(valid.all())
        y,x = np.meshgrid(*knot, indexing="ij")
        np.testing.assert_allclose(xyz, np.stack((2*x+1,3*y,8+y*x),axis=-1),
                                   rtol=0, atol=1e-12)
        self.grid[1,2] = -1
        knot, cell, valid = geometry(*args)
        xyz = positions(self.grid, knot, cell, valid)
        np.testing.assert_array_equal(valid, (x<1)|(x>=3)|(y>=2))
        self.assertTrue(np.isnan(xyz[~valid]).all())
        rowcol, nearest, inside = coarse_address(knot, valid, self.grid.shape[:2])
        self.assertTrue(np.isnan(rowcol[~inside]).all())
        self.assertTrue((nearest[~inside]==-1).all())

    def test_domain_and_terminal_knot(self):
        q, i, ok = axis(153, 10, .3, 3)
        self.assertTrue(ok.any() and (~ok).any())
        self.assertTrue((i==1).all())
        last = (np.array([3.]),np.array([4.]))
        xyz = positions(self.grid,last,(np.array([2]),np.array([3])),np.array([[True]]))
        np.testing.assert_array_equal(xyz[0,0],self.grid[-1,-1])
        address, near, inside = coarse_address(last,np.array([[True]]),[4,5])
        self.assertFalse(inside[0,0])
        self.assertEqual(near[0,0].tolist(),[-1,-1])

    def test_zero_weight_corner(self):
        self.grid[1,1] = -1
        knot, cell, valid = geometry(self.grid, (0,0), (1,1), (0.,0.))
        self.assertFalse(valid.item())
        self.assertTrue(np.isnan(positions(self.grid,knot,cell,valid)).all())

    def test_float32_seam(self):
        p = Plan("20260225160055")
        self.assertEqual(axis(7336,1,p.offset[1],127)[0][0],94.)
        g = np.ones((*p.knots,3), "f")
        g[:,95] = -1
        knot, _, valid = geometry(g,(2177,7335),(1,2),p.offset)
        self.assertEqual(valid.tolist(),[[True,False]])
        address, near, inside = coarse_address(knot, valid, p.knots)
        self.assertEqual(near.tolist(),[[[558,1879],[-1,-1]]])
        self.assertTrue(np.isnan(address[0,1]).all())

    def test_transfer_from_global_and_example(self):
        for s, global_at, target in [
            ("20260225160055",(7232,5568),(1853,1426)),
            ("20260225160055",(7171,5533),(1837,1417)),
            ("20260226123353",(3264,2368),(836,606)),
            ("20260226123353",(3203,2333),(820,597)),
            ("20260226123353",(3200,2306),(820,590)),
        ]:
            for example in (False,True):
                plan = Plan(s, example)
                grid = np.ones((*plan.knots,3),np.float32)
                test = dict(segment=s,example=example,global_start_yx=global_at,
                            input_support=np.ones((1,1),bool),valid=np.zeros((1,1),bool),
                            center=np.zeros((1,1),"u1"))
                test.update(start_yx=np.asarray(global_at)-plan.base,origin_yx=plan.base)
                with patch("coordinates.grid_at",return_value=grid):
                    loc = locate(test,None)
                    saved = {k:np.asarray(v) for k,v in test.items()}
                    loaded = locate(saved,None)
                    for key in loaded:
                        np.testing.assert_array_equal(loc[key],loaded[key])
                    for wrong in (np.array(1), np.array("False"), np.array([True])):
                        with self.assertRaisesRegex(ValueError,"identity"):
                            locate(dict(saved,example=wrong),None)
                self.assertEqual(tuple(loc["august_nearest_yx"][0,0]),target)
                self.assertTrue(loc["xyz_valid"].item())
                self.assertTrue(loc["august_in_grid"].item())

    def test_shifted_crop_rejected(self):
        plan = Plan("20260225160055", True)
        with self.assertRaisesRegex(ValueError,"outside the registered"):
            locate(dict(segment=plan.segment,example=True,global_start_yx=plan.base+1,
                        start_yx=[0,0],origin_yx=plan.base,center=np.zeros((1,1),"u1")), None)

    def test_tie_rounds_up_on_nominal_grid(self):
        p = Plan("20260225160055")
        at = (axis(2614,1,p.offset[0],128)[0], axis(7336,1,p.offset[1],127)[0])
        address, near, inside = coarse_address(at,np.array([[True]]),p.knots)
        self.assertTrue(inside.item())
        self.assertEqual(address.tolist(),[[[669.5,1879.5]]])
        self.assertEqual(near.tolist(),[[[670,1880]]])

    def test_no_silent_relocation(self):
        crop = dict(segment="20260225160055",august_in_grid=np.array([[True,False]]),
                    august_nearest_yx=np.array([[[100,12],[-1,-1]]]))
        zero = dict(volume_uuid="20250804134230",probability=np.zeros((1,1),"f"),
                    valid=np.array([[False]]), offset_um_along_flipped_normal=0.)
        with patch("read_coarse.read_crop",return_value=zero) as get:
            with self.assertRaisesRegex(ValueError,"August map and mesh disagree"):
                reader(crop,"store")
            zero["valid"][0,0] = True
            get.reset_mock()
            records = reader(dict(crop,segment=np.asarray(crop["segment"])),"store")
            self.assertIsInstance(get.call_args.args[1],str)
            self.assertEqual([x.kwargs["check_store"] for x in get.call_args_list],[True,False])
            self.assertEqual(records["reader29"][0,0],0.)
            self.assertTrue(np.isnan(records["reader28"][0,1]))


if __name__=="__main__":
    unittest.main()
