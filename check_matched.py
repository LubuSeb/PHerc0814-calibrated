"""Recount the two Scan-bridge candidates on 055 and optionally check CPU runs.

No parameters are needed to check the packaged arrays and reproduce counts.
Pass complete two-draw reports from key_control.py to also compare the input
bytes, scores, positions, supports and projected results. Exact comparison
can fail on other CPU backends even when the binary decisions match.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from canonical import CONVERTED, SHA256
from windows import require, sha


HERE = Path(__file__).resolve().parent
REFERENCE = "91d32e64ba7383b4b3b3539fc42913e4242483a45e1e86428953d177b125e571"
FIELDS = "e79ffec5ef95dc1b74e036591859f4c8fdb8dbbe6c6ea772dff25900d9a2f87c"
CUT = 7373
OPTIONS = ("archive", "native")


def load_reference():
    data = (HERE / "evidence/matched-replay.json.gz").read_bytes()
    require(sha(data) == REFERENCE, "Unexpected replay data")
    return json.loads(gzip.decompress(data))


def recount(reference):
    path = HERE / "evidence/matched-draws.npz"
    require(sha(path.read_bytes()) == FIELDS, "Unexpected score fields")
    out = []
    with np.load(path, allow_pickle=False) as data:
        for i, row in enumerate(reference["analytic"]["rows"]):
            control = reference["renderer"]["rows"][i]
            require(control["draw"] == row["draw"] == i + 1 and
                    control["origin"] == row["origin"], "Different candidate")
            prefix = f"draw{i+1}_"
            joint = data[prefix + "basic"]
            require(joint.shape == (384, 384) and joint.dtype == bool and joint.all(),
                    "Incomplete common support")
            hits = {}
            for mode in ("earlier", "archive", "rounded", "native", "delivered"):
                a = data[prefix + mode]
                require(a.shape == joint.shape and np.isfinite(a).all() and
                        0 <= a.min() <= a.max() <= 1, "Invalid score field")
                n = int(((a > .5) & joint).sum())
                sig = sha(a.tobytes())
                if mode in OPTIONS or mode == "rounded":
                    key = "archive" if mode == "rounded" else mode
                    loc = control if mode == "rounded" else row
                    stats = loc["fields"][key]
                    require(sig == stats["pixels"] and n == stats["active"] == stats["common_active"]
                            and stats["supported"] == loc["common"] == joint.size, "Wrong archived field")
                if mode == "delivered":
                    require(sig == row["delivery"]["official_sha256"], "Unexpected delivered map")
                hits[mode] = n
            out.append(hits)
    return out


def tile(folder, mode, start, pixels, score, model, segment):
    y, x = start
    path = folder / f"{mode}-{y}-{x}.npz"
    item = dict(sid=segment, mode=mode, start=start, pixels=pixels, recipe=model, scores=score)
    with np.load(path, allow_pickle=False) as data:
        require(sorted(data.files) == ["info", "scores"] and json.loads(str(data["info"])) == item,
                f"Unexpected tile metadata in {path.name}")
        v = data["scores"]
        require(v.shape == (256, 256) and v.dtype == np.float32 and sha(v.tobytes()) == score,
                f"Unexpected score array in {path.name}")


def verify(report, reference, folder=None):
    kind = report["knot_precision"]
    require(kind in reference, "Unrecognized knot convention")
    ref = reference[kind]
    require(set(report) == set(ref) and report["segment"] == ref["segment"]
            and report["blocks"] == ref["blocks"] and len(report["rows"]) == 2,
            "Expected both candidates and the full source inventory")
    model = report["predictor"]
    require(folder is None or model is not None, "A tile check requires a prediction report")
    if model is not None:
        expect = dict(ref["predictor"])
        require(model["weights"] in (CONVERTED, SHA256), "Unexpected model weights")
        for key in ("weights", "torch", "numpy"):
            require(isinstance(model[key], str) and model[key], "Missing model identity")
            expect[key] = model[key]
        require(model == expect, "Different prediction recipe")
    count = mismatch = 0
    fields = []
    for row, expected in zip(report["rows"], ref["rows"], strict=True):
        keys = {"draw", "incomplete", "origin", "windows"}
        if model is not None:
            keys |= {"cache_hits", "fields", "common"}
            if "delivery" in row:
                keys.add("delivery")
                if row["delivery"] != expected["delivery"]:
                    fields.append(f"draw {expected['draw']} delivery")
            hits = row["cache_hits"]
            require(set(hits) == set(OPTIONS) and all(type(n) is int and 0 <= n <= len(expected["windows"])
                    for n in hits.values()), "Invalid cache counts")
            require(row["common"] == expected["common"], "Unexpected support")
            if row["fields"] != expected["fields"]:
                fields.append(f"draw {expected['draw']} projection")
        require(set(row) == keys and all(row[k] == expected[k] for k in ("draw", "incomplete", "origin"))
                and len(row["windows"]) == len(expected["windows"]), "Wrong candidate or missing windows")
        for w, e in zip(row["windows"], expected["windows"], strict=True):
            keys = {"inputs", "missing", "yx"}
            require(all(w[k] == e[k] for k in keys), f"Model input differs at {e['yx']}")
            count += 1
            if model is not None:
                keys.add("scores")
                require(set(w["scores"]) == set(OPTIONS), "Incomplete scores")
                for k in OPTIONS:
                    if w["scores"][k] != e["scores"][k]:
                        mismatch += 1
                    if folder is not None:
                        mode = "rounded" if kind == "renderer" and k == "archive" else k
                        tile(folder, mode, w["yx"], w["inputs"][k], w["scores"][k], model, ref["segment"])
            require(set(w) == keys, "Unexpected window record")
    require(not mismatch and not fields,
            f"All {count} input pairs match. {mismatch} different score digests. "
            f"Additional field differences in {', '.join(fields) or 'none'}. Check CPU settings.")
    return count, 2 * count if model is not None else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*", help="Two-draw reports, with or without inference")
    parser.add_argument("--tiles", type=Path, help="Also read every prediction file used in the reports")
    args = parser.parse_args()
    if args.tiles and not args.reports:
        parser.error("--tiles needs at least one prediction report")
    try:
        ref = load_reference()
        print("Positions above 0.5. Pass at", CUT, "of", 384**2)
        for i, counts in enumerate(recount(ref), 1):
            print("Draw", i, counts)
        for p in args.reports:
            report = json.loads(p.read_bytes())
            inputs, predictions = verify(report, ref, args.tiles)
            label = f"{predictions} exact score digests" if predictions else "inputs only"
            print(p.name, report["knot_precision"], inputs, "input pairs,", label)
    except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
        parser.exit(1, f"Comparison stopped. {error}\n")


if __name__ == "__main__":
    main()
