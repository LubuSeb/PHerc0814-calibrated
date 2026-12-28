"""Exercise the companion on invented data only. No public downloads."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np

import replay_followup as replay
from windows import sha


def put(path, data):
    if not isinstance(data, bytes):
        data = (json.dumps(data, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha(data)


def raster(root, data):
    """Toy single shard with a 2 by 2 block index, including absent blocks."""
    body, index = bytearray(), bytearray()
    for y in (0, 512):
        for x in (0, 512):
            block = data[y:y+512, x:x+512]
            if not block.any():
                index += bytes([255]) * 16
                continue
            packed = imagecodecs.blosc_encode(block.tobytes(), numthreads=1)
            index += struct.pack("<QQ", len(body), len(packed))
            body += packed
    # The pinned decoder verifies the entire byte payload against this fixture.
    crc = 0xffffffff
    for byte in index:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    blob = bytes(body + index + struct.pack("<I", crc ^ 0xffffffff))
    shard = dict(index_location="end", chunk_shape=[512, 512],
                 codecs=[dict(name="bytes"), dict(name="blosc")],
                 index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")])
    meta = dict(node_type="array", zarr_format=3, shape=[1024, 1024], dimension_names=["y", "x"],
                data_type="uint8", fill_value=0, chunk_grid=dict(configuration=dict(chunk_shape=[1024, 1024])),
                codecs=[dict(name="sharding_indexed", configuration=shard)])
    return {"zarr.json": put(root/"zarr.json", dict(node_type="group")),
            "0/zarr.json": put(root/"0/zarr.json", meta), "0/c/0/0": put(root/"0/c/0/0", blob)}


def synthetic(root, cache):
    order = [("0139" if i < 2 else "1667") + f"-toy{i}" for i in range(7)]
    origins = np.array([[256, 256], [512, 512]], "<i4")
    cfg = dict(cores=origins.tolist(), shape=[1024, 1024], blocks=[[0, 0]],
               windows=[[128, 128]], selected_groups=[[0, 0], [1, 1]], available_cores=2, available_groups=2)
    charts = {
        tag: dict(cfg, source=f"PHerc{tag[:4]}/segments/{tag}/surface-volumes/"
                  "2.399um-0.22m-78keV-volume-20260102150214.zarr/")
        for tag in order
    }
    plan = put(root/"plan.json", dict(order=order, charts=charts))
    code = {f"kit/{k}.py": sha(Path(sys.modules[k].__file__).read_bytes()) for k in replay.MODULES}
    code["run/freeze27.py"] = "mock program"
    study = put(root/"analysis27.json", dict(plan=plan, code=code))
    strict = np.array([False, True])
    seals, targets, samples = {}, {}, {}
    for i, name in enumerate(order):
        src = f"PHerc{name[:4]}/segments/{name}/ink-labels/2.399um-volume-20260102150214/20260918/"
        mask = np.ones((1024, 1024), "u1")
        mask[0, 0] = 0   # first 640 square only
        ink = np.zeros_like(mask)
        if i == 5:
            ink.fill(1)
        elif i != 6:
            ink[256:384:2, 256:384] = 255
        data = {"validation": mask, "supervision": np.ones_like(mask), "inklabels": ink}
        pins = {k: raster(cache/src/(k+".zarr"), v) for k, v in data.items()}
        y = np.stack([ink[r:r+128, c:c+128] != 0 for r, c in origins])
        info = dict(source=src, shape=cfg["shape"], pins=pins, target=sha(y.tobytes()))
        targets[name] = dict(info=info)
        folder = root/"model"/name
        cases = {f"{r},{c}": dict.fromkeys(("128", "384", "400", "512", "640"), 0) for r, c in origins}
        cover = put(folder/"coverage.json", dict(plan=plan, source=name, cases=cases))
        sample = dict(origin=origins, group=origins//512*512, labels=y,
                      strict=strict, include=np.ones(2, bool))
        scores = {}
        for mode in replay.MODES:
            p = y.astype("<f4") if mode == "smooth" else np.full(y.shape, 0.5, "<f4")
            s = np.ones(y.shape, bool)
            saved = io.BytesIO()
            np.savez_compressed(saved, origin=origins, score=p, support=s)
            file = put(folder/(mode+".npz"), saved.getvalue())
            scores[mode] = dict(file=file, origins=sha(origins.tobytes()), probabilities=sha(p.tobytes()),
                                support=sha(s.tobytes()), windows=1, valid=y.size)
            sample[mode] = p
        samples[name] = sample
        seals[name] = dict(id=name, input=name, coverage=cover, groups=2, blocks=1, cores=2, modes=scores,
                           strict_mask=sha(strict.tobytes()), strict=1, plan=plan)
    freeze = dict(plan=plan, analysis=study, program=code["run/freeze27.py"], charts=seals,
                  full_archive_reverified=True, no_target_arrays_before_lock=True)
    first, second, third = replay.RECORDS
    f = put(root/first, freeze)
    t = put(root/second, dict(plan=plan, freeze=f, charts=targets))
    report = replay.evaluate(order, samples.__getitem__)
    r = put(root/third, report)
    digest = put(root/"replay.json", {first:f, second:t, third:r})
    return dict(PLAN=plan, ANALYSIS=study, TOTALS=(14, 7, 14, 7, 21)), digest, order


class IndependentExpectations(unittest.TestCase):
    def test_tied_precision_and_pair_count(self):
        from sampling_metrics import measures
        # Both tied points enter at precision 1/2. Recall reaches one at 2/3.
        # The two positives win 2.5 of the four possible pair comparisons.
        row = measures(np.array([1, 0, 1, 0], bool), np.array([.8, .8, .2, .1]))
        self.assertAlmostEqual(row["ap"], 7/12)
        self.assertAlmostEqual(row["auc"], 5/8)

    def test_a_positive_mean_alone_is_insufficient(self):
        from sampling_followup import aggregate, PAIRS
        for changes, failed in [
            ([-.01, -.01, .1, .1, .1, .1, .1], "both_scroll_means_positive"),
            ([.05, .01, .5, -.03, -.03, -.03, -.03], "every_omit_chart_positive")
        ]:
            charts = {}
            self.assertGreater(sum(changes), 0)
            for i, ap in enumerate(changes):
                name = ("0139" if i < 2 else "1667") + f"-test{i}"
                scores = {"change": {a+"-"+b: {"ap": ap, "auc": 0.0} for a,b in PAIRS}}
                charts[name] = dict(groups=[], primary=dict(pooled=scores), validation640=dict(pooled=None))
            result = aggregate(charts)["sign_check"]
            self.assertFalse(result[failed])
            self.assertFalse(result["meets_rule"])


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root, self.cache = Path(tmp.name)/"study", Path(tmp.name)/"cache"
        self.network = self.enterContext(patch("pinned_labels.urlopen", side_effect=AssertionError("network")))
        constants, self.digest, self.order = synthetic(self.root, self.cache)
        self.enterContext(patch.multiple(replay, **constants))

    def tearDown(self):
        self.network.assert_not_called()

    def test_sibling_annotation_must_fail_before_reading(self):
        key = "evaluation/targets.json"
        targets = json.loads((self.root/key).read_bytes())
        a, b = [targets["charts"][k]["info"] for k in self.order[:2]]
        a["source"] = b["source"]
        idx = json.loads((self.root/"replay.json").read_bytes())
        idx[key] = put(self.root/key, targets)
        wrong = put(self.root/"replay.json", idx)
        with patch.object(replay, "load_chart", side_effect=AssertionError("premature read")):
            with self.assertRaisesRegex(ValueError, "annotation records"):
                replay.run(self.root, wrong, self.cache)

    def test_matched_cli_and_known_deltas(self):
        out = self.root/"new.json"
        argv = ["replay_followup.py", str(self.root), "--sha256", self.digest,
                "--cache", str(self.cache), "--save", str(out)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            replay.main()
        report = json.loads(out.read_bytes())
        summary = report["summary"]
        ap = summary["comparisons"]["primary"]["smooth-native"]["ap"]
        self.assertEqual((ap["defined"], ap["mean"]), (5, 0.75))
        self.assertEqual(ap["directions"]["undefined"], self.order[-2:])
        self.assertTrue(summary["sign_check"]["meets_rule"])
        row = report["charts"][self.order[0]]
        self.assertEqual(row["validation640"]["cores"], 1)
        self.assertIsNone(row["validation640"]["pooled"]["change"]["smooth-native"]["ap"])
        self.assertEqual(row["omit_groups"]["undefined"], 1)
        self.assertEqual(row["primary"]["pooled"]["scores"]["native"]["fp"], 24576)
        self.assertEqual(len(summary["leave_one_group_out"]), 14)

    def test_preflight_before_any_mask(self):
        for key in ("antialias.npz", "coverage.json"):
            with self.subTest(key=key), patch("followup_data.role_grid") as reader:
                path = self.root/"model"/self.order[-1]/key
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                    replay.run(self.root, self.digest, self.cache)
                reader.assert_not_called()
                path.write_bytes(original)

    def test_no_silent_fallback(self):
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            replay.run(self.root, "0"*64, self.cache)
        with self.assertRaises(FileNotFoundError):
            replay.run(self.root, self.digest, self.root/"empty")
        path = self.cache/"PHerc0139/segments/0139-toy0/ink-labels/2.399um-volume-20260102150214/20260918/inklabels.zarr/0/c/0/0"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            replay.run(self.root, self.digest, self.cache)

    def test_rebound_covers_do_not_hide_missing_support(self):
        # Even with a new, internally consistent index, a missing CT column
        # on the very last chart must abort before opening the first role.
        name = self.order[-1]
        path = self.root/"model"/name/"coverage.json"
        cov = json.loads(path.read_bytes())
        cov["cases"]["512,512"]["640"] = 1
        self.assert_rebound_rejected(name, {"coverage": put(path, cov)}, "support or population")

    def test_strict_mask_cannot_be_substituted(self):
        # Same count, different Boolean vector. The raster check must catch it.
        change = {"strict_mask": sha(np.array([True, False]).tobytes())}
        self.assert_rebound_rejected(self.order[0], change, "Validation interior differs")

    def assert_rebound_rejected(self, name, changes, message):
        first, second, _ = replay.RECORDS
        index = json.loads((self.root/"replay.json").read_bytes())
        frozen = json.loads((self.root/first).read_bytes())
        targets = json.loads((self.root/second).read_bytes())
        frozen["charts"][name].update(changes)
        index[first] = targets["freeze"] = put(self.root/first, frozen)
        index[second] = put(self.root/second, targets)
        digest = put(self.root/"replay.json", index)
        with self.assertRaisesRegex((ValueError, RuntimeError, AssertionError), message):
            replay.run(self.root, digest, self.cache)

    def test_disagreeing_reference(self):
        key = replay.RECORDS[-1]
        report = json.loads((self.root/key).read_bytes())
        report["summary"]["leave_one_group_out"][0]["overall_mean"] = -0.75
        index = json.loads((self.root/"replay.json").read_bytes())
        index[key] = put(self.root/key, report)
        digest = put(self.root/"replay.json", index)
        with self.assertRaisesRegex((ValueError, RuntimeError, AssertionError), "disagrees"):
            replay.run(self.root, digest, self.cache)


if __name__ == "__main__":
    unittest.main()
