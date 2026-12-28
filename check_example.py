"""Recheck a 384-square registered example without downloading scans or weights.

Run this after exporting the example in docs/MAPS.md. On the rendering
machine pass the example folder containing run/, tiles/ and registered/.
A portable copy can put the contents of run/ directly beside registered/.
This checks a saved replay. It does not rerun inference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from assemble import assemble
from coordinates import locate
from read_map import read_bundle, read_crop
from render import check_pixels, check_render
from score import read_job
from read_tiles import plan as tile_plan
from stackcheck import sha
from windows import Plan, Source, require


def compare_stack(origin, blocks, records, decoded):
    """Match nine local tiles to their global positions in the full March stack.

    records[*].sha256 covers only the 62-plane model slab. Compute separate
    digests over all 109 planes, allowing an equivalent render to be repacked.
    """
    require(len(blocks) == len(records) == len(decoded) == 9, "Expected nine tiles")
    encoded = 0
    for block, item in zip(blocks, records):
        y, x = block.row * 128, block.col * 128
        local = (y - origin[0], x - origin[1])
        require([y, x] == item["start"] and local in decoded, "Wrong tile position")
        require(decoded[local] == block.decoded, f"Full stack differs at {y}, {x}")
        encoded += int(block.digest is not None and block.digest == item["physical"])
    require(len({(b.row, b.col) for b in blocks}) == 9, "Duplicate tile")
    return encoded


def check(folder):
    folder = Path(folder)
    root = folder/"run" if (folder/"run").is_dir() else folder
    bundle = folder/"registered"
    proof = root/"verified.json"
    stack = root/"stack.zarr"
    original = json.loads(proof.read_bytes())
    segment = original["id"]
    plan = Plan(segment, True)
    require(original["mode"]=="example" and original["example"] is True, "Expected a small example")

    decoded = {}

    def record_full_depth(y, x, tile):
        require(tile.shape == (109, 128, 128) and (y, x) not in decoded, "Invalid local tile")
        decoded[y, x] = sha(tile.tobytes())

    origin = plan.base.tolist()
    report = check_render(stack, segment, "example", origin, [109,384,384], 2.399,
                          observe=record_full_depth)
    check_pixels(report)
    _, blocks = tile_plan(segment, "fine", origin, (384, 384), joined=True)
    encoded = compare_stack(origin, blocks, report["tiles"], decoded)
    for k in ("files", "levels", "tiles", "support", "origin_yx", "level0_sha256"):
        require(report[k] == original[k], f"Stack differs from its record at {k}")

    src = Source(plan, stack, proof)
    src.check_reference()
    tiles = read_job(folder/"tiles", src)
    scores, coverage, seen = assemble(tiles)
    record = json.loads((bundle/"maps/registration.json").read_bytes())
    require(len(seen)==4 and {str(k):v for k,v in seen.items()} == record["windows"],
            "Prediction window changed")
    size = (384,384)
    view = read_bundle(bundle, (0,0), size)
    actual = read_crop(bundle/"maps", stack, proof, (0,0), size, bundle/"sensitivity")
    for k in ("center", "input_support", "coverage", "conservative", "crop_pixel_to_uv"):
        require(np.array_equal(view[k], actual[k]), f"Export differs at {k}")
    require(np.array_equal(view["coverage"], coverage) and
            np.array_equal(np.nan_to_num(view["probability"]), scores), "Blend changed")
    require(int(view["valid"].sum()) == int(view["conservative"].sum()) == 128**2,
            "Incomplete example")
    mapped = locate(view, root/"restored")
    require(mapped["xyz_valid"].all() and mapped["august_in_grid"].all(),
            "Example is outside paired geometry")
    at = (192,192)
    print(segment, "verified", report["level0_sha256"])
    print("Full March stack agrees at all nine tiles. Identical encodings", encoded, "of 9")
    print("109 planes, all pyramid levels, four prediction windows and both masks")
    print("Global March row and column", plan.base+at, "CT", int(view["center"][at]),
          "probability", float(scores[at]))
    print("Nearest August row and column", mapped["august_nearest_yx"][at])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
