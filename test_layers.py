"""A reversed but structurally consistent pyramid must never get verified.json."""
import contextlib
import hashlib
import io
import json
from unittest import TestCase, main, mock

import imagecodecs
import numpy as np
import test_render
from render import HERE, check_pixels, check_render, layer_reference, publish_proof


class PixelChecks(TestCase):
    def test_registered_inputs(self):
        for segment, modes in json.loads((HERE/"coarse-inputs.json").read_bytes()).items():
            for mode,item in modes.items():
                ref = layer_reference(segment,mode)
                self.assertEqual(ref["shape"],item["shape"])
                self.assertEqual(ref["sha256"],item["level0"])
                report = dict(id=segment, mode=mode, origin_yx=[0,0],
                              levels=[dict(shape=item["shape"])],level0_sha256=item["level0"])
                check_pixels(report)
                with self.assertRaisesRegex(ValueError,"origin"):
                    check_pixels(dict(report,origin_yx=[0,1]))
                with self.assertRaisesRegex(ValueError,"level zero"):
                    check_pixels(dict(report,level0_sha256="3"*64))

    def test_layer_order(self):
        f = test_render.RenderTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.fixture(28,384,9.362,1)
        def run(reverse):
            ramp = np.arange(1,29,dtype="u1")
            if reverse:
                ramp = ramp[::-1]
            for i in range(6):
                side = min(128,384>>i)
                data = np.broadcast_to(ramp[:,None,None],(28,side,side)).tobytes()
                b = imagecodecs.blosc_encode(data)
                for chunk in (f.stack/str(i)).glob("0/*/*"):
                    chunk.write_bytes(b)
            with contextlib.redirect_stdout(io.StringIO()):
                return check_render(f.stack,f.segment,"coarse28",[0,0],[28,384,384],9.362)
        # Substitute only this fixture's geometric footprint and expected bytes.
        # All six levels, all tiles and all headers go through the production checks.
        with mock.patch("render.expected_blocks",return_value=layer_support(f.segment)):
            normal = run(False)
            wrong = run(True)
        self.assertEqual(normal["levels"],wrong["levels"])
        self.assertEqual(normal["support"],wrong["support"])
        planned = np.broadcast_to(np.arange(1,29,dtype="u1")[:,None,None], (28,128,128))
        expected = hashlib.sha256(planned.tobytes()*9).hexdigest()
        self.assertEqual(normal["level0_sha256"],expected)
        with mock.patch("render.layer_reference",return_value=dict(shape=[28,384,384],
                                                                   origin=[0,0],sha256=expected)):
            with self.assertRaisesRegex(ValueError,"level zero"):
                publish_proof(f.root,wrong)
            self.assertFalse((f.root/"verified.json").exists())
            publish_proof(f.root,normal)
        self.assertTrue((f.root/"verified.json").exists())


def layer_support(segment):
    from render import expected_blocks
    return expected_blocks(segment,"example")


if __name__=="__main__":
    main()
