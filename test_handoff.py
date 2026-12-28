"""Small install fixture. Real scans, GPU and network are unnecessary."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import handoff as kit


def sample(root):
    data = b"example"
    score = "PHerc0814-20260225160055-9.362um-volume-20250804134230-t2-local-tile384-stride192"
    def asset(path, key):
        return dict(path=path, member=key, sha256=kit.digest(data), bytes=len(data))
    row = dict(segment="20260225160055", renderer="coarse28", supported=1, shape_zyx=[28, 1, 1],
               historical_url="https://example.org/", original_mesh="id1", original_stack="id2",
               local_recipe="local",
               depth_zip="Depth/PHerc0814-20260225160055-depth28.zip",
               mesh_zip="Review/Start.zip", maps_zip="August-scores/August.zip",
               sampling=dict(volume="20250804134230", revision="2", pitch_um=9.362,
                             grid="coarse", mesh_at_plane=13.5, input_slice=[6, 23], input_center=14,
                             input_offset_um=4.681, tile=384, stride=192,
                             checkpoint_sha256=kit.RENDERERS["coarse28"][-1]),
               mesh={"meta.json": asset("mesh/sample/meta.json", "meta.json")},
               depth_receipts={"mask.tif": asset("depth/mask.tif", "depth-mask")},
               output={"score.tif": asset("ink/"+score+".tif", "score"),
                       "mask.tif": asset("support/mask.tif", "support"),
                       "probability_u16.tif": asset("support/probability_u16.tif", "uint16"),
                       "registration.json": asset("support/registration.json", "calibration")},
               preview={**asset("ink/downsampled/"+score+"-ds8.jpg", "jpg"),
                        "source": "image.jpg", "source_sha256": kit.digest(data)},
               zarr=dict(path="surface/9.362um-volume-20250804134230-t2.zarr",
                         tree_sha256=kit.zarr_tree([["0/1", len(data), kit.digest(data)]])))
    base = "measurements/20260225160055/coarse28/maps/"
    prefix = "PHerc0814-August/20260225160055/reader28/"
    row["output"]["measured.tif"] = asset(base+"score.tif", prefix+"score.tif")
    for f, spec in row["output"].items():
        if f == "measured.tif":
            continue
        spec["member"] = prefix + f
        if f != "score.tif":
            spec["path"] = base + f
    record = dict(segment=row["segment"], mode="coarse28", volume=row["sampling"]["volume"],
                  shape_yx=[1, 1], support=1, planes=[6, 23], window=384, stride=192,
                  checkpoint=kit.RENDERERS["coarse28"][-1],
                  files={f: {"sha256": kit.digest(data)}
                         for f in ("mask.tif", "probability_u16.tif", "score.tif")})
    registration = kit.encode(record)
    row["output"]["registration.json"].update(sha256=kit.digest(registration), bytes=len(registration))
    (root / "image.jpg").write_bytes(data)
    packages = {}
    for key, group in (("depth_zip", "depth_receipts"), ("mesh_zip", "mesh"), ("maps_zip", "output")):
        path = root / Path(row[key]).name
        with zipfile.ZipFile(path, "x") as z:
            for entry, a in row[group].items():
                if entry != "measured.tif":
                    z.writestr(a["member"], registration if entry == "registration.json" else data)
            if key == "depth_zip":
                z.writestr(path.stem + "/stack.zarr/0/1", data)
        packages[row[key]] = dict(bytes=path.stat().st_size, sha256=kit.file_hash(path))
    return dict(pairs=[row], notice="Test\n", packages=packages)


class HandoffTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        here = patch.object(kit, "HERE", self.root)
        here.start()
        self.addCleanup(here.stop)
        self.index = sample(self.root)
        self.rows = self.index["pairs"]
        self.row, = self.rows
        self.dest = self.root / "moved tree"

    def stage(self, maps_only=False):
        found = kit.verify_archives(self.root, self.rows, maps_only, self.index["packages"])
        kit.stage(self.index, self.rows, maps_only, found, self.dest)

    def test_wrong_phase_member(self):
        item = self.row["output"]["probability_u16.tif"]
        item["member"] = item["member"].replace("reader28", "reader29")
        with self.assertRaisesRegex(ValueError, "archive member"):
            self.stage(True)
        self.assertFalse(self.dest.exists())

    def test_reader_receipt_disagrees(self):
        item = self.row["output"]["probability_u16.tif"]
        item["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Registration"):
            self.stage()
        self.assertFalse(self.dest.exists())

    def test_paired_receipt_once(self):
        sid = self.row["segment"]
        obj = dict(path=f"measurements/restored/{sid}/receipt.json",
                   member=f"PHerc0814-Start/meshes/{sid}/receipt.json", sha256="d"*64)
        self.row["paired_receipt"] = obj
        fine = dict(self.row, renderer="fine")
        self.assertEqual(list(kit.restore_receipts([fine])), [])
        self.assertEqual(list(kit.restore_receipts([fine, self.row])), [(fine["mesh_zip"], obj)])
        with self.assertRaises(ValueError):
            list(kit.restore_receipts([self.row, self.row]))
        fine["paired_receipt"] = dict(obj, sha256="a"*64)
        with self.assertRaises(ValueError):
            list(kit.restore_receipts([fine, self.row]))

    def test_exact_registration(self):
        kit.check_pair(self.row)
        for key, wrong in [("mesh_at_plane", 14), ("input_offset_um", 0), ("revision", None),
                           ("input_slice", [5, 22]), ("stride", 384), ("volume", "20260309142202")]:
            row = copy.deepcopy(self.row)
            row["sampling"][key] = wrong
            with self.assertRaises(ValueError):
                kit.check_pair(row)
        for key, wrong in [("depth_zip", "Depth/PHerc0814-20260225160055-depth29.zip"),
                           ("shape_zyx", [29, 1, 1]), ("local_recipe", "reader29")]:
            with self.assertRaises(ValueError):
                kit.check_pair({**self.row, key: wrong})
        with self.assertRaises(ValueError):
            kit.pick(self.rows, renderer="coarse")
        with self.assertRaises(ValueError):
            kit.pick(self.rows, segment="20260226123353")

    def test_reject_wrong_parent(self):
        for key, wrong in (("path", "foo/downsampled/other-ds8.jpg"), ("source_sha256", "0"*64)):
            with self.assertRaises(ValueError):
                kit.check_pair({**self.row, "preview": {**self.row["preview"], key: wrong}})

    def test_never_merge_duplicate_or_partial_copies(self):
        name = self.row["depth_zip"]
        f = self.root / name
        f.parent.mkdir()
        f.write_bytes((self.root / f.name).read_bytes())
        with self.assertRaises(ValueError):
            kit.locate(self.root, name)
        with self.assertRaises(FileNotFoundError):
            kit.verify(self.index, self.root)

    def test_edited_input_cannot_create_output(self):
        path = self.root / Path(self.row["maps_zip"]).name
        path.write_bytes(b"X" * path.stat().st_size)
        with self.assertRaises(ValueError):
            self.stage()
        self.assertFalse(self.dest.exists())

    def test_omit_only_depth(self):
        (self.root / Path(self.row["depth_zip"]).name).unlink()
        self.stage(True)
        self.assertFalse(kit.verify(self.index, self.dest)["stacks_included"])
        self.assertFalse((self.dest / self.row["zarr"]["path"]).exists())
        with self.assertRaises(FileExistsError):
            self.stage(True)
        (self.dest / self.row["output"]["mask.tif"]["path"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            kit.verify(self.index, self.dest)

    def test_full_relocation_and_changed_tile(self):
        self.stage()
        other = self.root / "relocated"
        self.dest.rename(other)
        self.assertTrue(kit.verify(self.index, other)["stacks_included"])
        tile = other / self.row["zarr"]["path"] / "0/1"
        tile.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            kit.verify(self.index, other)

    def test_unexpected_files_and_bad_paths(self):
        self.stage()
        (self.dest / "stale-score.tif").touch()
        with self.assertRaises(ValueError):
            kit.verify(self.index, self.dest)
        for name in ("/x", "../x", "a//b", "c:/x", "./x", "a\\b"):
            with self.assertRaises(ValueError):
                kit.relative(name)


if __name__ == "__main__":
    unittest.main()
