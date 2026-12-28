"""Show both March surface volumes at one sample location, over all 109 planes.

Inputs are an extracted 384-square sample and a cache of public March blocks.
The offline viewer keeps both native arrays. The left pane uses the nearest
archived center for each calibrated point. Their positions generally differ.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

import archive_center
import check_example
import depth_guard
from find_point import axes
from historical_depth import historical
from read_tiles import plan
from stackcheck import read_tile, sha
from windows import Plan, publish, require


HERE = Path(__file__).resolve().parent


def sample_ct(stack, segment, start):
    """Match the decoded sample to all nine tiles of the complete render."""
    _, blocks = plan(segment, "fine", start, (384, 384), joined=True)
    require(len(blocks) == 9, "Sample must cover three complete blocks per axis")
    result = np.empty((109, 384, 384), np.uint8)
    for k, block in enumerate(blocks):
        i, j = divmod(k, 3)
        require([128 * block.row, 128 * block.col] == [start[0] + i*128, start[1] + j*128],
                "Unexpected CT order")
        tile = read_tile((stack / f"0/0/{i}/{j}").read_bytes(), (109, 128, 128))
        require(sha(tile.tobytes()) == block.decoded, "Sample CT differs from full archive")
        result[:, i*128:(i+1)*128, j*128:(j+1)*128] = tile
    return result


def historical_ct(segment, start, cache, fetch):
    ref = archive_center.reference(segment)
    registered = axes(segment)
    mapping = [axis["original"][origin:origin+384] for axis, origin in
               zip(registered, start, strict=True)]
    spans = []
    lookups = []
    for a in mapping:
        require(a.shape == (384,) and np.all(np.isin(np.diff(a), [0, 1])),
                "Nonmonotonic or incomplete registration")
        spans.append([int(a[0]), int(a[-1]) + 1])
        lookups.append((a - a[0]).tolist())
    slab = historical(dict(prefix=ref["prefix"], old_ranges=spans,
                           sha256={"0/.zarray":ref["header"], **ref["keys"]}), cache, fetch)
    require(slab.shape == (109, 99, 99) and slab.any(axis=0).all(),
            "Unexpected archive extent or empty CT column")
    # Nominal displacement from a calibrated center to its nearest archive
    # center on each mesh axis. The distance in the raw scan can differ.
    deltas = []
    for axis, pos, a in zip(registered, start, mapping, strict=True):
        knots = axis["knot"][pos:pos+384]
        change = ((a.astype(float) + 0.5) / 20 - knots) * 187.24
        require(np.all(np.abs(change) <= 187.24/40 + 1e-8), "Not the nearest center")
        deltas.append(change.round(8).tolist())
    return slab, [v[0] for v in spans], lookups, deltas


def array_data(array):
    require(array.dtype == np.uint8 and array.shape[0] == 109, "Wrong CT array")
    raw = array.tobytes()
    return dict(shape=list(array.shape), data=base64.b64encode(raw).decode("ascii"),
                sha256=sha(raw))


def build(example, cache, fetch=False):
    check_example.check(example)
    root = example / "run" if (example / "run").is_dir() else example
    segment = json.loads((root / "verified.json").read_bytes())["id"]
    start = Plan(segment, True).base.tolist()
    fresh = sample_ct(root / "stack.zarr", segment, start)
    old, origin, offsets, deltas = historical_ct(segment, start, cache, fetch)
    limits = depth_guard.evaluate(root / "restored", segment, "fine", start, [384, 384])
    require(limits["projected"].all() and (limits["first_plane"] == 0).all()
            and (limits["last_plane"] == 108).all() and not limits["full_flags"].any(),
            "These views require a sample that passes both local orientation checks")
    info = dict(segment=segment, start=start, origin=origin, offsets=offsets,
                delta_um=deltas, fresh=array_data(fresh), archive=array_data(old))
    for label in ("archive", "fresh"):
        print(label, info[label]["shape"], info[label]["sha256"], flush=True)
    return info


def write(scene, output):
    template = (HERE / "planes.html.in").read_text("utf-8")
    require(template.count("__DATA__") == 1, "Missing template marker")
    data = json.dumps(scene, separators=(",", ":"), allow_nan=False)
    require("<" not in data and "&" not in data, "Unexpected metadata")
    page = template.replace("__DATA__", data).encode("utf-8")
    publish(output, lambda f: f.write(page))
    print(output.name, len(page), sha(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Extracted March sample")
    parser.add_argument("--cache", type=Path, required=True, help="Historical data root")
    parser.add_argument("--fetch", action="store_true", help="Download missing historical blocks")
    parser.add_argument("--output", type=Path, required=True, help="New offline HTML file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new .html file in an existing directory")
    write(build(args.sample, args.cache, args.fetch), args.output)


if __name__ == "__main__":
    main()
