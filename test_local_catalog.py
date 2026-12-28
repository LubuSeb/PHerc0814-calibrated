"""No CT, reader, images or installation needed. Test the metadata projection only."""
from pathlib import Path
import tempfile
import unittest

import local_catalog as lc


SID = "20260225160055"
MARCH, AUGUST = "20260309142202", "20250804134230"


def row(mode):
    august = mode == "coarse28"
    target = AUGUST if august else MARCH
    folder = f"PHerc0814/segments/{SID}-auto_grown_20260225160055913"
    base = f"{target}-t2" if august else target
    return dict(segment=SID, renderer=mode, local_recipe="local-" + mode,
                sampling=dict(volume=target, revision="2" if august else None,
                              pitch_um=9.362 if august else 2.399),
                mesh={"meta.json": {"path": f"{folder}/mesh/{base}.tifxyz/meta.json"}},
                output={"score.tif": {"path": f"{folder}/ink-detection/{base}.tif"}},
                preview={"path": f"{folder}/ink-detection/downsampled/{base}-ds8.jpg"},
                zarr={"path": f"{folder}/surface-volumes/{base}.zarr"})


class LocalCatalogTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_scoped_projection(self):
        for modes in (("coarse28",), ("fine",), ("fine", "coarse28"), ("coarse28", "fine")):
            for stacks in (False, True):
                with self.subTest(modes=modes, stacks=stacks):
                    rows = [row(mode) for mode in modes]
                    sample = lc.project(self.root, rows, stacks)["samples"]["PHerc0814"]
                    self.assertEqual(sample["sample"]["properties"]["type"], "scroll")
                    seg = sample["segments"][SID]
                    # Villa surfaces() requires a record for the original scan, even for August alone.
                    self.assertEqual(seg["original_volume_id"], MARCH)
                    self.assertEqual(seg["properties"]["original_volume_downscale"], 1)
                    self.assertEqual(sample["volumes"][MARCH]["properties"]["pixel_size_um"], 2.399)
                    self.assertTrue(all(not v.get("data") for v in sample["volumes"].values()))
                    for volume in sample["volumes"].values():
                        self.assertIs(volume["properties"]["z_direction_is_top_to_bottom"], True)
                        self.assertIs(volume["properties"]["left_handed_coordinates"], False)
                    assets = seg["data"]
                    self.assertEqual(len({a["id"] for a in assets}), len(rows)*(3+int(stacks)))
                    self.assertEqual(len(assets), len(rows)*(3+int(stacks)))
                    for r in rows:
                        target = r["sampling"]["volume"]
                        items = {a["type"]:a for a in assets if a["parameters"]["target_volume"] == target}
                        self.assertEqual(len(items), 3+int(stacks))
                        self.assertEqual("layers-zarr" in items, stacks)
                        self.assertIn("tifxyz-transformed", items)
                        for item in items.values():
                            self.assertEqual(item["parameters"].get("transform_revision"), r["sampling"]["revision"])
                            origin, = item["origins"]
                            root, = origin["access_roots"]
                            self.assertEqual(root, {"type":"file", "url":self.root.as_posix()})
                            self.assertFalse(Path(origin["path"]).is_absolute())
                        for kind in ("ink-detection", "ink-detection-downsampled"):
                            p = items[kind]["parameters"]
                            self.assertEqual((p["model_id"],p["render_level"]), (r["local_recipe"],0))
                        jpg = items["ink-detection-downsampled"]
                        self.assertEqual(jpg["parameters"]["downscale"], 8)
                        self.assertEqual(jpg["creation_info"]["derived_from"]["source_path"],
                                         items["ink-detection"]["origins"][0]["path"])

    def test_ambiguous_root_and_duplicate_target(self):
        bad = self.root / "#3153"
        bad.mkdir()
        with self.assertRaises(ValueError):
            lc.project(bad, [row("fine")], False)
        with self.assertRaises(ValueError):
            lc.project(self.root, [row("coarse28")]*2, False)


if __name__ == "__main__":
    unittest.main()
