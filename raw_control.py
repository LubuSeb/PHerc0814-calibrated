"""Explore the same locations on the unaveraged May scan, with no new fit."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from detail import CENTER, HIGH, PIN, STEP, coefficients, cosine, grid
from detail_gallery import REFERENCE, check, verify
from oracle import chart_coordinates, linear_ct
from preview import bring, raw_keys
from restore import sha, write_json
from stackcheck import require

HERE = Path(__file__).parent
REFERENCE_RAW = "99d00ca41c7349bd08b28bf122a14f684c9288f78cc1a28e31bacd10953940cd"


def inputs(name, run, args, catalog, pins, references):
    cache = args.cache
    scan = catalog["other"]
    case = catalog["cases"][name]
    check(run["fields"][name], case)
    with np.load(args.run / name / "fields.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    verify(arrays, case, references[name])
    bring(cache, "", case["grid"], args.fetch)
    surface = grid((cache / next(iter(case["grid"]))).parent)
    n, m = np.array(case["shape_fine"]), np.array(case["shape_other"])
    require(tuple(m) == surface.shape[:2], "Surface dimensions")
    base = np.array(case["origin"]) + np.array(case["offset"])
    window = np.mgrid[128:512, 128:512].reshape(2, -1).T
    positions = np.concatenate((window, window + np.array(case["shift"])))
    coords = ((positions + base)*STEP + .5)*m/n - .5
    xyz, _ = chart_coordinates(coords, surface)
    record = pins["cases"][name]
    require(raw_keys(xyz) == set(record["blocks"]), "Unexpected CT block set")
    blocks = {"0/.zarray": pins["raw_header"], **record["blocks"]}
    bring(cache, scan, blocks, args.fetch)
    values, keys = linear_ct(xyz, cache / scan, blocks, progress=0)
    require(set(keys) == set(record["blocks"]), "Missing data")
    return arrays, values.reshape(2, 384, 384)


def measure(arrays, values):
    center = [(r-128, c-128) for r, c in CENTER]
    fresh, cubic = (coefficients(arrays[k], CENTER, HIGH) for k in ("fresh", "cubic"))
    results = {}
    for kind, field in zip(("zero", "fit"), values):
        other = coefficients(field, center, HIGH)
        a, b = cosine(fresh, other), cosine(cubic, other)
        results[kind] = dict(native=a, cubic=b, delta=a-b)
    return results


def average(rows, mode):
    values = [r[mode] for r in rows.values()]
    stats = {k: float(np.mean([r[k] for r in values])) for k in ("native", "cubic", "delta")}
    stats.update(n=len(values), win=sum(r["delta"] > 0 for r in values),
                 positive_win=sum(r["delta"] > 0 and r["native"] > 0 for r in values))
    return stats


def replay(args):
    spec = (HERE / "detail-pins.json.gz").read_bytes()
    blob = (HERE / "raw-pins.json.gz").read_bytes()
    refs = (HERE / "detail-reference.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(spec) == PIN and sha(blob) == REFERENCE_RAW and sha(refs) == REFERENCE,
            "Reference data changed")
    catalog = json.loads(gzip.decompress(spec))
    pins = json.loads(gzip.decompress(blob))
    references = json.loads(refs)
    run = json.loads((args.run / "agreement.json").read_bytes())
    require(pins["study"] == PIN and pins["scan"] == catalog["other"]
            and pins["cases"].keys() == catalog["cases"].keys() == references.keys()
            and run["plan"] == catalog["plan"] and run["shift_lock"] == catalog["fit"]
            and run["renderer"], "Use the native detail.py run with --save")
    names = sorted(catalog["cases"]) if args.site == "all" else [args.site]
    require(set(names) <= run["fields"].keys() <= catalog["cases"].keys(), "Incomplete replay")
    total = sum(len(pins["cases"][n]["blocks"]) for n in names)
    print(total * 2, "MiB of May L0 blocks before cache reuse", flush=True)
    rows = {}
    for name in names:
        rows[name] = measure(*inputs(name, run, args, catalog, pins, references))
        for mode, scores in rows[name].items():
            for k, value in scores.items():
                reference = pins["cases"][name]["scores"][mode][k]
                require(abs(value - reference) < 1e-8, f"Mismatched score at {name}")
        print(name, rows[name], flush=True)
    return dict(note="Post hoc L0 sensitivity on existing fields using the L1 shifts",
                study=PIN, blocks=total, rows=rows,
                summary={mode: average(rows, mode) for mode in ("zero", "fit")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Native detail.py output, including fields.npz")
    parser.add_argument("--site", required=True, help="One field name or all")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh output file")
    result = replay(args)
    write_json(args.output, result)
    print(result["summary"])
