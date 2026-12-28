"""Replay the Scan-bridge placement gate on the six PHerc0814 T2 surfaces.

This independent, fixed-data check uses the public meshes and six reference
prediction TIFFs. No CT, model, registration fit or human ink labels are used.
See docs/BRIDGE.md for the original-code run and its limits.
"""
import argparse
import io
import json
import math
import os
from pathlib import Path
import tempfile
import zlib

import numpy as np
import tifffile

from restore import get_file, restore_pair, sha, verified_manifest
from windows import publish, require

KEYS_SHA = "f71680e5708ee56d73aefe622cde4e0d6549a236230ad532f9647a682f43f4aa"
SIDE = 384
MIN_ACTIVE = (SIDE * SIDE + 19) // 20
LIMIT = 200


def keys():
    b = Path(__file__).with_name("bridge-keys.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(b) == KEYS_SHA, "Unexpected Scan-bridge reference list")
    return json.loads(b)["rows"]


def source(cache, key, digest, fetch, short=None):
    target = cache / (short or key)
    if os.path.lexists(target):
        require(target.is_file() and target.stat().st_size <= 2_000_000, f"Bad cached input {target}")
        raw = target.read_bytes()
        require(sha(raw) == digest, f"Changed input {target}")
        return raw
    if not fetch:
        raise FileNotFoundError(f"Missing {target}. Use --fetch to populate this cache.")
    raw = get_file(None, key, digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    publish(target, lambda f: f.write(raw))
    return raw


def cumulative(active):
    require(active.ndim == 2 and active.dtype == bool and active.size < 2**31, "Unexpected mask")
    out = np.zeros(tuple(n + 1 for n in active.shape), dtype=np.int32)
    np.cumsum(active, axis=1, dtype=np.int32, out=out[1:, 1:])
    np.cumsum(out, axis=0, dtype=np.int32, out=out)
    return out


def complete(mask, width):
    if min(mask.shape) <= width:
        return np.empty((0, 2), dtype=np.intp)
    q = cumulative(mask)
    count = q[width:, width:] - q[:-width, width:] - q[width:, :-width] + q[:-width, :-width]
    return np.argwhere(count == width * width)


def activity(reference, points):
    """Integer key samples only. The identity mapping is checked by the caller."""
    require(reference.dtype == np.uint8 and reference.ndim == 2, "Expected an 8-bit prediction TIFF")
    require(points.ndim == 2 and points.shape[1] == 2 and len(points) > 0, "No valid window origins")
    y, x = points.T
    h, w = reference.shape
    require(y.min() >= 0 and x.min() >= 0 and y.max() + SIDE <= h and x.max() + SIDE <= w,
            "Reference crop outside the chart")
    q = cumulative(reference >= 128)
    return q[y + SIDE, x + SIDE] - q[y, x + SIDE] - q[y + SIDE, x] + q[y, x]


def gate(name, valid, reference, before, after):
    require(len(before) == len(after) == 2 and before[0] == before[1] and after[0] == after[1]
            and 0 < after[0] < before[0], "Expected two known square grids")
    old, new = 1 / before[0], 1 / after[0]
    widths = [math.ceil(SIDE / step) + 1 for step in (old, new)]
    require(widths == [76, 21] and new == 20, "Spacing does not describe the T2 repair")
    require(reference.shape == tuple(20 * n for n in valid.shape), "Non-identity key resampling")
    require(len(complete(valid, widths[0])) == 0, "Unexpected old placement, full selector required")
    points = 20 * complete(valid, widths[1])
    counts = activity(reference, points)
    good = counts >= MIN_ACTIVE
    # Match the published segment-specific permutation of row-major starts.
    rng = np.random.default_rng([2026, zlib.crc32(name.encode())])
    order = rng.permutation(len(points))
    hits = np.flatnonzero(good[order[:LIMIT]])
    first = int(hits[0]) if hits.size else None
    choice = int(order[first]) if first is not None else None
    return dict(starts=len(points), above=int(good.sum()), best=int(counts.max()),
                first=None if first is None else first + 1,
                place=None if choice is None else points[choice].tolist(),
                picked=None if choice is None else int(counts[choice]))


def one(segment, spec, record, cache, fetch, scratch):
    total = 0
    for m in spec["meshes"].values():
        for filename, digest in m["sha256"].items():
            total += len(source(cache, m["key"] + "/" + filename, digest, fetch))
    require(total == record["mesh_bytes"], "Mesh file lengths changed")
    raw = source(cache, record["key"], record["sha256"], fetch, "key-" + segment + ".tif")
    require(len(raw) == record["bytes"], "Reference length changed")
    reference = tifffile.imread(io.BytesIO(raw))
    folder = restore_pair(segment, scratch, cache)
    entry = spec["meshes"]["coarse"]
    root = cache / entry["key"]
    new = folder / root.name
    before = json.loads((root / "meta.json").read_bytes())
    raw = (new / "meta.json").read_bytes()
    after = json.loads(raw)
    require(before["scale"] == record["source_scale"] and sha(raw) == record["restored"]
            and after == dict(before, scale=after["scale"]), "Unexpected metadata edit")
    valid = np.ones(spec["grid_rc"], dtype=bool)
    for axis in "xyz":
        kind = axis + ".tif"
        raw = (new / kind).read_bytes()
        require(sha(raw) == entry["sha256"][kind], "Coordinates changed")
        plane = tifffile.imread(io.BytesIO(raw))
        require(plane.shape == valid.shape, "Coordinate shape changed")
        valid &= np.isfinite(plane) & (plane >= 0)
    result = gate(record["name"], valid, reference, before["scale"], after["scale"])
    require(result == {k: record[k] for k in result}, f"Selection differs for {segment}: {result}")
    return dict(result, old_place=None, restored_sha256=record["restored"],
                reference_sha256=record["sha256"], input_bytes=record["bytes"] + total)


def replay(cache, fetch=False):
    items, meshes = keys(), verified_manifest()
    require(len(items) == 6 and set(meshes) == set(items), "Unexpected segment population")
    with tempfile.TemporaryDirectory(prefix="sb-") as directory:
        rows = {sid: one(sid, meshes[sid], items[sid], cache, fetch, Path(directory))
                for sid in sorted(items)}
    return dict(rows=rows, selector_sha256=KEYS_SHA, minimum_active=MIN_ACTIVE, limit=LIMIT,
                input_bytes=sum(v["input_bytes"] for v in rows.values()),
                recovered=sum(v["place"] is not None for v in rows.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True, help="Short writable path for the public inputs")
    p.add_argument("--fetch", action="store_true", help="Download missing pinned inputs, about 6.5 MiB")
    p.add_argument("--output", type=Path, help="Optional new JSON file")
    args = p.parse_args()
    if args.output and os.path.lexists(args.output):
        raise FileExistsError(args.output)
    result = replay(args.cache, args.fetch)
    print("Segment          Old   Complete   Pass  Start (row, column)")
    for sid, v in result["rows"].items():
        label = "no activity match" if v["place"] is None else str(tuple(v["place"]))
        print(f"{sid}   none  {v['starts']:8}  {v['above']:5}  {label}")
    print(f"{result['recovered']}/6 placements recovered. Activity is measured on a prediction map.")
    if args.output:
        raw = (json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
        publish(args.output, lambda f: f.write(raw))


if __name__ == "__main__":
    main()
