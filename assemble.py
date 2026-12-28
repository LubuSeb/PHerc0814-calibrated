"""Assemble the registered, masked, CPU FP32 Canonical prediction.

Scores encode the model output. A zero outside the support mask is a placeholder.
Coordinates are (row, column) in the unrotated L0 render.
"""
import argparse
import functools
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from canonical import file_hash
from restore import write_json
from score import inputs, read_job
from windows import OFFSETS, Plan, Source, require, sha

EDGE = np.hanning(256).astype("f")
HANN = np.outer(EDGE, EDGE)
HANN /= HANN.sum()


def blend(read, indices):
    """Use all four global contributors in row-major order, even at mask edges."""
    require(len(indices) == 4 and np.all(np.diff(indices) > 0), "Expected four ordered windows")
    top = np.zeros((128,128), dtype="f")
    weight = np.zeros_like(top)
    support = None
    for index, (y, x) in zip(indices, 128 - OFFSETS):
        value, valid = read(int(index))
        roi = np.s_[y:y+128, x:x+128]
        if support is None:
            support = valid[roi]
        require(np.array_equal(support, valid[roi]), f"Inconsistent support in window {index}")
        top += value[roi] * HANN[roi] * support
        weight += HANN[roi] * support
    require(np.array_equal(weight > 0, support) and np.all(weight[support] > 6e-5),
            "Wrong blend weights")
    return np.clip(top / np.maximum(weight, 1e-6), 0, 1), support


def assemble(tiles):
    plan = tiles.source.plan
    seen = {}

    @functools.lru_cache(maxsize=240)
    def read(index):
        prob, mask = tiles.load(index)
        seen[index] = file_hash(tiles.name(index))
        return prob, mask

    score = np.zeros(plan.shape, np.float32)
    coverage = np.zeros(plan.shape, np.uint8)
    for (r, c), flags, indices in zip(plan.cores-plan.base, plan.flags, plan.ids):
        values, support = blend(read, indices)
        area = np.s_[r:r+128, c:c+128]
        require(not coverage[area].any(), "Overlapping cores")
        coverage[area] = flags * support
        score[area] = values * (coverage[area] > 0)
    require(set(seen) == set(plan.windows), "Some predictions were not checked")
    return score, coverage, seen


def save_image(path, array):
    t = 10000 / 2.399
    tifffile.imwrite(path, array, photometric="minisblack", metadata=None, tile=(256,256),
                     resolution=(t,t), resolutionunit="CENTIMETER", compression="zlib", maxworkers=1)
    check = tifffile.imread(path, maxworkers=1)
    require(check.dtype == array.dtype and np.array_equal(array,check), f"Readback failed for {path}")
    return dict(sha256=file_hash(path), pixels=sha(array.tobytes()), dtype=str(array.dtype))


def export(tiles, dest):
    plan = tiles.source.plan
    require(not dest.exists(), "Use a fresh output directory")
    score, flags, seen = assemble(tiles)
    observed = int(np.count_nonzero(flags))
    strict = int(np.count_nonzero(flags == 7))
    require(observed > 0 and strict > 0, "Empty result")
    step = float(np.float32(2.399 / 187.24))
    # SurfaceRegistration takes XY pixel centers to continuous surface UV.
    # The renderer uses float32 pitch, while meta.json carries a double.
    ratio = step / (2.399 / 187.24)
    dy, dx = plan.base + plan.offset
    matrix = [[ratio, 0.0, float(dx*ratio)], [0.0, ratio, float(dy*ratio)]]
    record = dict(segment=plan.segment, example=plan.example, source=tiles.recipe,
                  job=tiles.fingerprint, assembly=file_hash(__file__), windows=seen,
                  nominal_um_per_pixel=2.399, full_yx=plan.canvas.tolist(),
                  origin_yx=plan.base.tolist(), shape_yx=list(score.shape),
                  knots_yx=plan.knots.tolist(), step=step, offset_yx=plan.offset.tolist(),
                  pixel_to_uv=matrix, pixel_to_uv_order="XY local pixel centers to UV of corrected mesh",
                  transform="knot_yx = (native_local_yx + origin_yx + offset_yx) * step",
                  center_plane=54, normal="flipped", raster="zero-based, unrotated",
                  candidates=int(np.count_nonzero(plan.flags)), scored=observed, strict=strict,
                  excluded_by_ct=int(np.count_nonzero(plan.flags)) - observed,
                  flags={"1": "original geometry and CT support", "2": "also passes later geometry",
                         "4": "also passes the window orientation check"},
                  note="Only mask.tif == 255 is scored. Use strict.tif == 255 for all three checks.",
                  files={})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        staging = Path(work) / "maps"
        staging.mkdir()
        files = record["files"]
        files["probability.tif"] = save_image(staging/"probability.tif", score)
        files["score.tif"] = save_image(staging/"score.tif", (score * 255).astype("u1"))
        files["mask.tif"] = save_image(staging/"mask.tif", (flags > 0).astype("u1") * 255)
        files["strict.tif"] = save_image(staging/"strict.tif", (flags == 7).astype("u1") * 255)
        files["coverage.tif"] = save_image(staging/"coverage.tif", flags)
        write_json(staging/"registration.json", record)
        require(not dest.exists(), "Output directory appeared")
        staging.rename(dest)
    print(plan.segment, len(seen), "windows", observed, "scored", strict, "strict", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = Plan(args.segment, args.example)
    source = Source(plan, args.stack, args.proof)
    source.check_reference()
    export(read_job(args.tiles, source), args.output)


if __name__ == "__main__":
    main()
