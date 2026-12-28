"""Post hoc negative comparison. Pair each March field with every May field.

All 225 registrations use only the two perimeters. The 210 wrong pairs reuse
the same 15 fields. They do not form independent trials or a statistical null.
"""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from detail import BORDER, CENTER, HIGH, LOW, PIN, coefficients, cosine
from detail_gallery import REFERENCE, check, verify
from restore import sha, write_json
from stackcheck import require

HERE = Path(__file__).parent
SHIFTS = list(product(range(-4, 5), repeat=2))


def fixed_fields(run):
    bundle = (HERE / "detail-pins.json.gz").read_bytes()
    refs = (HERE / "detail-reference.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(bundle) == PIN and sha(refs) == REFERENCE, "Reference changed")
    spec = json.loads(gzip.decompress(bundle))
    hashes = json.loads(refs)
    report = json.loads((run / "agreement.json").read_bytes())
    require(report["plan"] == spec["plan"] and report["shift_lock"] == spec["fit"]
            and report["fields"].keys() == spec["cases"].keys() == hashes.keys()
            and report["renderer"], "Use detail.py all with --renderer and --save")
    for name, case in sorted(spec["cases"].items()):
        with np.load(run / name / "fields.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        check(report["fields"][name], case)
        verify(arrays, case, hashes[name])
        yield name, case, arrays


def register(names, low, targets):
    selected = {}
    for dest in names:
        bank = {s: coefficients(targets[dest], BORDER, LOW, s) for s in SHIFTS}
        for source in names:
            values = {s: cosine(low[source], b) for s, b in bank.items()}
            selected[source, dest] = min(
                SHIFTS, key=lambda s: (-values[s], s[0]**2 + s[1]**2, s))
    return selected


def pool(rows):
    out = {"pairs": len(rows), "boundary": sum(int(r["boundary"]) for r in rows)}
    for mode in ("zero", "refit", "source_lock", "target_lock"):
        out[mode] = {k: float(np.mean([r[mode][k] for r in rows]))
                     for k in ("fresh", "cubic", "delta")}
    return out


def evaluate(run):
    low, targets, high, cases = {}, {}, {}, {}
    for name, case, data in fixed_fields(run):
        low[name] = coefficients(data["cubic"], BORDER, LOW)
        targets[name] = data["target"]
        high[name] = [coefficients(data[k], CENTER, HIGH) for k in ("fresh", "cubic")]
        cases[name] = case
    names = sorted(cases)
    require(len(names) == 15, "Incomplete replay")
    best = register(names, low, targets)
    for name in names:
        require(list(best[name, name]) == cases[name]["shift"], "Diagonal fit changed")
    rows = []
    for dest in names:
        cache = {}
        for source in names:
            sh = best[source, dest]
            r = dict(source=source, target=dest, matched=(source == dest),
                     same=cases[source]["id"] == cases[dest]["id"], boundary=max(map(abs, sh)) == 4)
            for tag, shift in [("zero", (0, 0)), ("refit", sh),
                               ("source_lock", best[source, source]), ("target_lock", best[dest, dest])]:
                if shift not in cache:
                    cache[shift] = coefficients(targets[dest], CENTER, HIGH, shift)
                a, b = [cosine(x, cache[shift]) for x in high[source]]
                r[tag] = dict(shift=shift, fresh=a, cubic=b, delta=a-b)
                if r["matched"]:
                    mode = "zero" if tag == "zero" else "fitted"
                    ref = cases[source]["controls"][mode]
                    require(max(abs(a-ref["fresh"]), abs(b-ref["cubic"])) < 1e-8, "Diagonal score")
            rows.append(r)
    wrong = [r for r in rows if not r["matched"]]
    summary = dict(matched=pool([r for r in rows if r["matched"]]), wrong=pool(wrong),
                   same_chart_wrong=pool([r for r in wrong if r["same"]]),
                   other_chart=pool([r for r in wrong if not r["same"]]))
    return dict(study=PIN, note="Reused fields, descriptive control only", summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh output file")
    result = evaluate(args.run)
    write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2))
