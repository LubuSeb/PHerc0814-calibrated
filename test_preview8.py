"""Reference pixels from libvips 8.17.3. No libvips dependency for replay."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import imagecodecs
import numpy as np
import tifffile

import preview8


class Reduction(unittest.TestCase):
    def test_native_rounding_and_extent(self):
        actual = hashlib.sha256()
        for a in range(8):
            for b in range(8):
                y, x = np.indices((136+a, 128+b))
                pixels = (y*x*17 + x**2 + 3*y + 71*(x % 7)).astype('u1')
                array = preview8.resize8(pixels)
                self.assertEqual(array.shape, ((140+a)//8, (132+b)//8))
                actual.update(array.tobytes())
        self.assertEqual(actual.hexdigest(),
                         "00bad6bb8b59599bed584b000cfa8ab1b1681a01564b351fc428f51f0e7a34ee")

    def test_one_uint8_plane(self):
        for pixels in (np.zeros((64, 64), 'u2'), np.zeros((31, 64), 'u1'),
                       np.zeros((64, 64, 3), 'u1')):
            with self.assertRaises(ValueError):
                preview8.resize8(pixels)

    def test_jpeg_and_parent_registration(self):
        with tempfile.TemporaryDirectory() as root:
            maps = Path(root)
            a = np.arange(64 * 81, dtype='u1').reshape(64, 81)
            path = maps / "score.tif"
            tifffile.imwrite(path, a)
            doc = dict(shape_yx=list(a.shape), files={"score.tif": dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                pixels=hashlib.sha256(a.tobytes()).hexdigest(), dtype="uint8")})
            reg = maps / "registration.json"
            reg.write_text(json.dumps(doc))
            jpeg = preview8.render(maps)
            self.assertEqual(imagecodecs.jpeg8_decode(jpeg).shape, (8, 10))
            self.assertNotIn(b"Exif\x00", jpeg)
            doc["shape_yx"].reverse()
            reg.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                preview8.render(maps)
            doc["shape_yx"].reverse()
            reg.write_text(json.dumps(doc))
            tifffile.imwrite(path, 255 - a)
            with self.assertRaises(ValueError):
                preview8.render(maps)


if __name__ == "__main__":
    unittest.main()
