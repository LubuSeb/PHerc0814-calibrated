"""Segmented local ZIPs should behave exactly like the original ZIP."""
import hashlib
from io import BytesIO
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import depth_parts
import handoff
import piece_zip as spans


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Across(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sid = "20260225160055"
        name = f"PHerc0814-{self.sid}-depth109.zip"
        data = BytesIO()
        pixels = random.Random(37).randbytes(1801)
        self.pixels = pixels
        self.key = Path(name).stem + "/stack.zarr/0/1"
        with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as z:
            with z.open(self.key, "w", force_zip64=True) as f:
                f.write(pixels)
            z.writestr("receipt.json", b"{}\n")
            z.comment = b"example"
        self.body = data.getvalue()
        self.files = []
        self.row = dict(name=name, bytes=len(self.body), sha256=digest(self.body), parts=[])
        # Boundaries inside the header, payload, central directory and final record.
        a = 0
        for i, b in enumerate([8, 320, 634, len(self.body)-76, len(self.body)-7, len(self.body)], 1):
            p = self.root / (name+f".part{i:03}")
            self.files.append(p)
            piece = self.body[a:b]
            p.write_bytes(piece)
            self.row["parts"].append(dict(name=p.name, bytes=b-a, offset=a, sha256=digest(piece)))
            a = b
        self.expected = dict(bytes=len(self.body), sha256=digest(self.body))
        self.pieces = spans.Pieces(self.root, self.row)
        stub = patch.object(spans, "inventory", return_value={self.sid:self.row})
        stub.start()
        self.addCleanup(stub.stop)

    def verify(self):
        return spans.verified(self.root, self.sid, self.expected)

    def test_seek(self):
        data = BytesIO(self.body)
        src = [BytesIO(p.read_bytes()) for p in self.files]
        rng = random.Random(410)
        with spans.PieceStream(self.row, src) as f:
            self.assertTrue(f.seekable() and f.readable())
            for p in [x["offset"] for x in self.row["parts"]] + [len(self.body),len(self.body)+2]:
                for n in (0,1,7,128,-1):
                    self.assertEqual(f.seek(p), data.seek(p))
                    self.assertEqual(f.read(n), data.read(n))
                    self.assertEqual(f.tell(), data.tell())
            for _ in range(600):
                pos = rng.randint(0,len(self.body)+20)
                origin = rng.randrange(3)
                offset = pos - [0,data.tell(),len(self.body)][origin]
                self.assertEqual(f.seek(offset,origin),data.seek(offset,origin))
                n = rng.randrange(3200)
                self.assertEqual(f.read(n),data.read(n))
            with self.assertRaises((ValueError,OSError)):
                f.seek(-1)
            with self.assertRaises(ValueError):
                f.seek(0,42)
        with self.assertRaises(ValueError):
            f.tell()

    def test_repeated_open(self):
        package = self.verify()
        for _ in range(3):
            with spans.archive(package) as z:
                self.assertEqual(z.read(self.key),self.pixels)
                self.assertEqual(z.read("receipt.json"),b"{}\n")
                self.assertEqual(z.testzip(),None)
        for p in self.files:
            p.unlink()

    def test_stage_reassembles_zarr_without_join(self):
        entry = dict(path="layers.zarr",
                     tree_sha256=handoff.zarr_tree([["0/1",len(self.pixels),digest(self.pixels)]]))
        handoff.stage_zarr(self.verify(), self.root, entry)
        self.assertEqual((self.root/"layers.zarr/0/1").read_bytes(), self.pixels)
        self.assertFalse((self.root/self.row["name"]).exists())

    def test_stage_uses_expected_tree(self):
        entry = dict(path="layers.zarr",tree_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "Different CT"):
            handoff.stage_zarr(self.pieces, self.root, entry)

    def test_part_hash(self):
        a,b = self.files[1:3]
        a.write_bytes(b.read_bytes()[:a.stat().st_size])
        with self.assertRaisesRegex(ValueError, "Different bytes"):
            self.verify()

    def test_missing_piece(self):
        self.files[2].unlink()
        with self.assertRaisesRegex(ValueError,"Missing or incomplete"):
            self.verify()

    def test_trailing_piece_bytes(self):
        with self.files[-1].open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError,"Missing or incomplete"):
            self.verify()

    def test_foreign_zip_hash(self):
        self.expected["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"Wrong March ZIP"):
            self.verify()

    def test_concatenated_digest(self):
        self.row["sha256"] = self.expected["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"combined ZIP digest"):
            self.verify()

    def test_wrong_selection(self):
        for rows,maps in [([{"renderer":"coarse28"}],False),
                          ([dict(renderer="fine", segment=self.sid, depth_zip="x")],True)]:
            with self.assertRaisesRegex(ValueError,"requires a March"):
                handoff.verify_archives(self.root,rows,maps,{},self.root)

    def test_second_check_on_open(self):
        package = self.verify()
        self.files[1].write_bytes(b"")
        with self.assertRaisesRegex(ValueError,"Missing or incomplete"):
            with spans.archive(package):
                self.fail("unexpected ZIP")
        self.files[0].unlink()

    def test_read_truncation(self):
        src = [BytesIO(p.read_bytes()) for p in self.files]
        src[2] = BytesIO(b"")
        with spans.PieceStream(self.row, src) as f:
            with self.assertRaisesRegex(ValueError, "Truncated piece"):
                f.read()

    def test_reordered_offsets(self):
        published = depth_parts.inventory()[self.sid]
        original = dict(file=published["name"],bytes=published["bytes"],sha256=published["sha256"])
        depth_parts.validate(self.sid,published,original)
        bad = published["parts"]
        bad[1],bad[2] = bad[2],bad[1]
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            depth_parts.validate(self.sid,published,original)


if __name__ == "__main__":
    unittest.main()
