import unittest

from check_example import compare_stack
from read_tiles import Block


class LinkedExample(unittest.TestCase):
    def setUp(self):
        self.origin = [128, 384]
        self.blocks = []
        self.rows = []
        self.raw = {}
        for j in range(3):
            for i in range(3):
                encoded = f"compressed {j} {i}"
                raw = f"all planes {j} {i}"
                self.blocks.append(Block(j + 1, i + 3, raw, encoded, ()))
                self.rows.append(dict(start=[128 * (j + 1), 128 * (i + 3)],
                                      physical=encoded, sha256="input slab only"))
                self.raw[128*j, 128*i] = raw

    def compare(self):
        return compare_stack(self.origin, self.blocks, self.rows, self.raw)

    def test_exact(self):
        self.assertEqual(self.compare(), 9)

    def test_new_compression(self):
        self.rows[6]["physical"] = "other"
        self.assertEqual(self.compare(), 8)

    def test_slab_is_insufficient(self):
        self.raw[128, 256] = self.rows[5]["sha256"]
        with self.assertRaisesRegex(ValueError, "Full stack differs"):
            self.compare()

    def test_incomplete(self):
        del self.raw[128, 0]
        with self.assertRaisesRegex(ValueError, "nine tiles"):
            self.compare()

    def test_origin(self):
        self.origin[0] += 128
        with self.assertRaisesRegex(ValueError, "Wrong tile position"):
            self.compare()

    def test_reorder(self):
        self.blocks.reverse()
        with self.assertRaisesRegex(ValueError, "Wrong tile position"):
            self.compare()

    def test_duplicate(self):
        self.rows[3] = self.rows[1]
        self.blocks[3] = self.blocks[1]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
