"""Optional geometry sensitivity mask for a PHerc0814 Canonical map.

Reject a whole contributing 256-pixel window if the local sampling
orientation can reverse at any of its pixel centers in the model slab.
A mask value of 255 means the pixel had strict support and all four
of its contributors passed. The original prediction remains unchanged.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from assemble import save_image
from canonical import file_hash, SHA256
from restore import verified_manifest, write_json
from windows import MASKS, Plan, require, sha, stamp

PITCH = float(np.float32(2.399 / 187.24))
LOW, HIGH = -31, 30   # offsets from plane 54, indices 23 through 84 inclusive


def normals(grid):
    """Vertex tangents use both neighbors where possible and one otherwise."""
    valid = np.isfinite(grid).all(axis=2)
    def tangent(axis):
        a = np.pad(grid, ((1,1),(1,1),(0,0)), constant_values=np.nan)
        if axis == 1:
            before, after = a[1:-1,:-2], a[1:-1,2:]
        else:
            before, after = a[:-2,1:-1], a[2:,1:-1]
        return np.where(np.isfinite(after), after, grid) - np.where(np.isfinite(before), before, grid)
    h = np.cross(tangent(1), tangent(0))
    length = np.linalg.norm(h, axis=2)
    h[~valid | (length == 0)] = np.nan
    return h / length[...,None]


def vertices(plan, folder):
    mesh = verified_manifest()[plan.segment]["meshes"]["fine"]
    data = []
    for axis in "xyz":
        key = axis+".tif"
        require(file_hash(folder/key) == mesh["sha256"][key], "Wrong coordinates for "+key)
        data.append(tifffile.imread(folder/key, maxworkers=1))
    grid = np.stack(data, axis=2).astype(float)
    require(np.array_equal(grid.shape[:2], plan.knots), "Unexpected grid shape")
    grid[grid[...,0] == -1] = np.nan
    return grid, normals(grid)


def minimum(a, b, c, lo=LOW, hi=HIGH):
    """Minimum of a*d*d + b*d + c on a closed interval in depth."""
    end = np.minimum((a*lo+b)*lo+c, (a*hi+b)*hi+c)
    inside = (a > 0) & (b + 2*lo*a < 0) & (b + 2*hi*a > 0)
    end[inside] = c[inside] - .25 * b[inside]**2 / a[inside]
    return end


def losses(points, unit_normals, v, u):
    """Evaluate the Jacobian on the ideal linear chart, with flipped offsets."""
    i, j = v.astype(int), u.astype(int)
    a, b = (u-j)[:,None], (v-i)[:,None]

    def partials(field):
        base = field[i, j]
        x = field[i, j+1] - base
        y = field[i+1, j] - base
        d = field[i+1, j+1] - base - x - y
        return base + a*x + b*(y+a*d), x + b*d, y + a*d

    def dot(l, r):
        return np.einsum("ij,ij->i", l, r)

    _, x, y = partials(points)
    h, hx, hy = partials(unit_normals)
    length = np.sqrt(dot(h,h))
    require(np.all(length > 0), "Undefined normal within a model window")
    w = h / length[:,None]

    def derivative(t):
        return (t - dot(t,w)[:,None]*w) / length[:,None]

    # P = S - d*w. Cross(Pu,Pv) is quadratic in the plane offset d.
    wx, wy = derivative(hx), derivative(hy)
    c = np.cross(x, y)
    b1 = -np.cross(wx, y) - np.cross(x, wy)
    a1 = np.cross(wx, wy)
    require(np.isfinite(c).all() and (dot(c,c) > 0).all(), "Degenerate base cell")

    def test(axis):
        return minimum(dot(a1,axis), dot(b1,axis), dot(c,axis)) <= 0

    return test(w).astype(np.uint8) + 2 * test(c).astype(np.uint8)


def detect(plan, mesh, batch=4):
    """Use a disjoint 128-square grid to inspect each input center just once."""
    points, orientation = vertices(plan, mesh)
    corners = np.array([[0,0],[0,128],[128,0],[128,128]], dtype=np.int32)
    lookup = np.unique((plan.starts[plan.windows,None,:] + corners).reshape(-1,2),axis=0)
    rr, cc = np.indices((128,128), dtype=np.int32)
    tally = {}
    bad = []
    for first in range(0,len(lookup),batch):
        places = lookup[first:first+batch]
        y = places[:,0,None,None] + rr
        x = places[:,1,None,None] + cc
        def coord(i,axis):
            return ((i.ravel()+plan.offset[axis])*PITCH).astype(np.float32).astype(float)
        flags = losses(points, orientation, coord(y,0), coord(x,1)).reshape(y.shape)
        for entry, slab in zip(places,flags):
            tally[tuple(entry)] = int(np.count_nonzero(slab))
        where = flags != 0
        if where.any():
            bad.append(np.column_stack((y[where], x[where], flags[where])))
    failures = np.concatenate(bad) if bad else np.empty((0,3), np.int32)
    failures = failures[np.lexsort((failures[:,1],failures[:,0]))].astype("<i4")
    hits = {i:sum(tally[tuple(o)] for o in plan.starts[i]+corners) for i in plan.windows}
    return {i:n for i,n in hits.items() if n}, failures, len(lookup)*128**2


def keep_mask(plan, failed, coverage=None):
    """Never reweight good tiles across a seam or recover a missing pixel."""
    output = np.zeros(plan.shape, np.uint8)
    counts = dict(supported=0, strict=0, exposed=0, strict_exposed=0)
    for (r,c), flags, indices in zip(plan.cores-plan.base, plan.flags, plan.ids):
        area = np.s_[r:r+128,c:c+128]
        observed = flags if coverage is None else coverage[area]
        require(np.all((observed == 0) | (observed == flags)), "Flags disagree with plan")
        n, m = np.count_nonzero(observed), np.count_nonzero(observed == 7)
        counts["supported"] += n
        counts["strict"] += m
        if any(int(i) in failed for i in indices):
            counts["exposed"] += n
            counts["strict_exposed"] += m
        else:
            output[area] = (observed == 7).astype(np.uint8) * 255
    if coverage is not None:
        require(np.count_nonzero(coverage) == counts["supported"], "Support outside plan")
    counts["retained"] = np.count_nonzero(output)
    require(counts["retained"] == counts["strict"]-counts["strict_exposed"], "Count mismatch")
    return output, {name:int(value) for name, value in counts.items()}


def validate(maps):
    path = maps / "registration.json"
    blob = path.read_bytes()
    record = json.loads(blob)
    segment, example = record["segment"], record["example"]
    require(segment in MASKS and type(example) is bool, "Unsupported input")
    plan = Plan(segment, example)
    src = record["source"]
    require(record["job"] == stamp(src) and src["segment"] == segment and src["example"] == example
            and src["mask"] == MASKS[segment] and src["input_planes"] == [23,85]
            and src["checkpoint"] == SHA256, "Wrong prediction job")
    ratio = PITCH / (2.399 / 187.24)
    dy, dx = plan.base + plan.offset
    affine = [[ratio, 0.0, dx*ratio], [0.0, ratio, dy*ratio]]
    require(record["knots_yx"] == plan.knots.tolist() and record["nominal_um_per_pixel"] == 2.399
            and np.array_equal(record["pixel_to_uv"], affine), "Wrong registered pixel transform")
    require(record["origin_yx"] == plan.base.tolist() and record["shape_yx"] == plan.shape.tolist()
            and record["full_yx"] == plan.canvas.tolist() and record["step"] == PITCH
            and record["offset_yx"] == plan.offset.tolist() and record["center_plane"] == 54
            and record["normal"] == "flipped" and set(record["windows"]) == set(map(str,plan.windows)),
            "Mismatched geometry")
    for name in ("coverage.tif", "mask.tif", "strict.tif", "score.tif", "probability.tif"):
        require(file_hash(maps/name) == record["files"][name]["sha256"], "Map changed: "+name)
    flags = tifffile.imread(maps/"coverage.tif", maxworkers=1)
    require(flags.dtype == np.uint8 and np.array_equal(flags.shape,plan.shape)
            and sha(flags.tobytes()) == record["files"]["coverage.tif"]["pixels"], "Bad coverage")
    for name, mask in (("mask.tif",flags != 0), ("strict.tif",flags == 7)):
        require(np.array_equal(tifffile.imread(maps/name,maxworkers=1), mask.astype("u1") * 255),
                "Inconsistent coverage for "+name)
    require(np.count_nonzero(flags) == record["scored"] and np.count_nonzero(flags==7) == record["strict"],
            "Unexpected support")
    return plan, flags, sha(blob)


def export(maps, mesh, dest):
    require(not dest.exists(), "Use a fresh destination")
    plan, flags, source = validate(maps)
    failed, bad, n = detect(plan, mesh)
    output, counts = keep_mask(plan, failed, flags)
    detail = [dict(index=int(i), yx=plan.starts[i].tolist(), affected=int(v)) for i,v in failed.items()]
    strict = set()
    for (r,c), indices in zip(plan.cores-plan.base, plan.ids):
        if (flags[r:r+128,c:c+128] == 7).any():
            strict.update(map(int, indices))
    for window in detail:
        window["has_strict_output"] = window["index"] in strict
    record = dict(segment=plan.segment, example=plan.example, registration_sha256=source,
                  mask_sha256=MASKS[plan.segment], script=file_hash(__file__),
                  origin_yx=plan.base.tolist(), shape_yx=plan.shape.tolist(),
                  slab=[LOW, HIGH], examined=n, suspect_centers=len(bad), bad_centers_sha256=sha(bad.tobytes()),
                  nonpositive_volume=int(np.count_nonzero(bad[:,2] & 1)),
                  nonpositive_projection=int(np.count_nonzero(bad[:,2] & 2)),
                  serialization="C-order int32 little endian, sorted [global y, global x, bits]. "
                                "Bit 1 is volume, bit 2 is projection. A center can have both.",
                  domain="Continuous offsets inclusive relative to plane 54. Global window origins in y,x. "
                         "Derivatives within the cell selected by the native float32 coordinate. "
                         "One-sided on knot lines. A zero Hann coefficient does not exempt a window.",
                  strict_windows=len(strict), strict_flagged_windows=len(strict.intersection(failed)),
                  windows=detail, counts=counts,
                  meaning="255 retains strict pixels with all contributors passing both local orientation tests. "
                          "0 means excluded or unknown. Never infer a zero score from this mask.",
                  limits="Bilinear geometry at raster centers through the model slab. "
                         "Between-center behavior, continuity of derivatives across cells, global overlap, "
                         "sheet identity and prediction accuracy are not tested.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"sensitivity"
        stage.mkdir()
        record["mask"] = save_image(stage/"conservative.tif", output)
        write_json(stage/"sensitivity.json", record)
        require(not dest.exists(), "Destination appeared")
        stage.rename(dest)
    print(plan.segment, len(failed), "windows flagged", counts, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path, help="Directory containing registration.json and the five TIFFs")
    parser.add_argument("--mesh", type=Path, required=True, help="Corresponding 2.399 micrometer TIFXYZ folder")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.maps, args.mesh, args.output)
