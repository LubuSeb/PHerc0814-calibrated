"""Synthetic tests for segmented delivery and reassembly. No large files."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import depth_parts as parts


def digest(b):
    return hashlib.sha256(b).hexdigest()


class PartsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.src, self.store, self.out = base/"source", base/"parts", base/"reconstructed"
        self.src.mkdir()
        self.sid = "20260225160055"
        self.name = f"PHerc0814-{self.sid}-depth109.zip"
        self.data = bytes(range(238))
        self.raw = self.src / self.name
        self.raw.write_bytes(self.data)
        self.target = self.out / self.name
        self.row = dict(name=self.name, bytes=len(self.data), sha256=digest(self.data), parts=[])
        for i, start in enumerate(range(0, len(self.data), 56), 1):
            b = self.data[start:start+56]
            self.row["parts"].append(dict(name=f"{self.name}.part{i:03}", bytes=len(b), offset=start, sha256=digest(b)))
        self.last = self.store / self.row["parts"][-1]["name"]
        self.orig = dict(file=self.name, bytes=len(self.data), sha256=digest(self.data))

    def test_inventory(self):
        with patch.object(parts, "LIMIT", 56):
            parts.validate(self.sid, self.row, self.orig)
            for key, bad in [("bytes", 55), ("sha256","bad"), ("offset", 1), ("name","other")]:
                row = self.row["parts"][0]
                value, row[key] = row[key], bad
                with self.assertRaises(ValueError):
                    parts.validate(self.sid, self.row, self.orig)
                row[key] = value
            self.row["parts"].pop()
            with self.assertRaises(ValueError):
                parts.validate(self.sid, self.row, self.orig)

    def test_roundtrip(self):
        parts.split(self.row, self.src, self.store)
        first = self.store / self.row["parts"][0]["name"]
        stat = first.stat()
        self.last.unlink()
        parts.split(self.row, self.src, self.store)
        self.assertEqual(stat.st_ino, first.stat().st_ino)
        self.assertEqual(stat.st_mtime_ns, first.stat().st_mtime_ns)
        parts.read_parts(self.row, self.store)
        parts.join(self.row, self.store, self.out)
        self.assertEqual(self.target.read_bytes(), self.data)
        with self.assertRaises(FileExistsError):
            parts.join(self.row, self.store, self.out)
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_last_piece_bad(self):
        parts.split(self.row, self.src, self.store)
        self.last.write_bytes(b"_"*self.last.stat().st_size)
        with self.assertRaises(ValueError):
            parts.split(self.row, self.src, self.store)
        with self.assertRaises(ValueError):
            parts.join(self.row, self.store, self.out)
        self.assertEqual(list(self.out.iterdir()), [])
        self.last.unlink()
        with self.assertRaises(ValueError):
            parts.join(self.row, self.store, self.out)
        self.assertFalse(self.target.exists())

    def test_truncated_input_and_full_digest(self):
        self.raw.write_bytes(self.data[:-1])
        with self.assertRaises(ValueError):
            parts.split(self.row, self.src, self.store)
        self.assertFalse(self.store.exists())
        self.raw.write_bytes(self.data)
        parts.split(self.row, self.src, self.store)
        self.row["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            parts.join(self.row, self.store, self.out)
        self.assertFalse(self.target.exists())

    def test_race_to_publish(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            with parts.publish(self.target, self.row) as f:
                f.write(self.data)
                self.target.write_bytes(b"keep")
        self.assertEqual(self.target.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
