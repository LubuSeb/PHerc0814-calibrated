"""Check the per-invocation source verification and reuse rules without network access."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from render import check_stamps, check_storage, file_hash, render, run_set, verify_blocks


class InputTest(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.pin = {}
        for i in range(129):
            key = str(i)
            blob = bytes([i])*100
            (self.root/key).write_bytes(blob)
            self.pin[key] = sha256(blob).hexdigest()
        self.seen = {}

    def check(self, pins, workers=4, scan="test", fetch=False):
        with redirect_stdout(io.StringIO()):
            verify_blocks(self.root,scan,pins,fetch,workers,self.seen)

    def test_hash_once_and_check_identity(self):
        with patch("render.file_hash",wraps=file_hash) as count:
            self.check(dict(list(self.pin.items())[:110]))
            self.check(dict(list(self.pin.items())[20:]), workers=1)
            check_stamps(self.root,self.pin,self.seen)
            self.assertEqual(count.call_count,129)
            self.seen = {}
            self.check(self.pin)
            self.assertEqual(count.call_count,258)

    def test_modified_input_stops_both_checks(self):
        self.check(self.pin)
        path = self.root/"22"
        path.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError,"Shared input"):
            self.check(self.pin)
        with self.assertRaisesRegex(ValueError,"changed during"):
            check_stamps(self.root,self.pin,self.seen)
        self.seen = {}
        with self.assertRaisesRegex(ValueError,"Wrong data"):
            self.check(self.pin)

    def test_wrong_digest_wrong_volume(self):
        self.check(self.pin)
        with self.assertRaisesRegex(ValueError,"Shared input"):
            self.check({"11":self.pin["0"]})
        with self.assertRaisesRegex(ValueError,"Shared input"):
            self.check(self.pin,scan="other")
        (self.root/"11").unlink()
        with self.assertRaisesRegex(ValueError,"Shared input"):
            self.check(self.pin)

    def test_change_during_read(self):
        def read_then_replace(path):
            h = file_hash(path)
            path.write_bytes(b"new")
            return h
        with patch("render.file_hash",side_effect=read_then_replace):
            with self.assertRaisesRegex(ValueError,"changed during verification"):
                self.check({"9":self.pin["9"]})

    def test_cache_hit_and_partial_final_batch(self):
        with patch("render.urlopen",side_effect=AssertionError("unexpected network")):
            self.check(self.pin,fetch=True)
            self.check(self.pin,fetch=True)
            self.assertEqual(len(self.seen),129)

    def test_output_disk_preflight_is_clean(self):
        before = set(self.root.iterdir())
        check_storage(self.root)
        self.assertEqual(before, set(self.root.iterdir()))

    def test_unsupported_disk_stops_before_inputs_or_renderer(self):
        args = SimpleNamespace(segment="20260225160055", mode="example", output=self.root/"one",
                               mesh=self.root/"meshes", ct=self.root/"ct", fetch=False,
                               renderer=self.root/"0")
        before = set(self.root.iterdir())
        with patch("os.link", side_effect=OSError("unsupported")), \
                patch("render.prepare_ct") as fetch, patch("render.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "hard links"):
                render(args)
            fetch.assert_not_called()
            run.assert_not_called()
        self.assertEqual(before, set(self.root.iterdir()))

    def test_duplicate_jobs_cannot_start(self):
        args = SimpleNamespace(segment="20260225160055",output=self.root/"one")
        with self.assertRaisesRegex(ValueError,"distinct segments"):
            run_set([args,args])
        other = SimpleNamespace(segment="20260226123353",output=self.root/"one")
        with self.assertRaisesRegex(ValueError,"distinct output"):
            run_set([args,other])
        self.assertFalse(args.output.exists())


if __name__=="__main__":
    unittest.main()
