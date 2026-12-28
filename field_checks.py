"""Repeat all 16 planned checks from the same registered fields and raw inputs.

Use after detail.py all --renderer ... --save. No additional downloads.
The separate sensitivity.py and mismatch.py tests are post hoc.
"""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from detail import BORDER, CENTER, HIGH, PIN, STEP, FY, FX, coefficients, grid
from mismatch import fixed_fields
from oracle import chart_coordinates, linear_ct
from preview import bring
from restore import sha, verified_manifest, write_json
from sensitivity import controls
from stackcheck import require

METHODS = ("linear", "keys", "cubic", "lanczos4", "ideal")
SHIFTS = [(y, x) for d in (1, 2, 8, 16) for y, x in ((d, 0), (-d, 0), (0, d), (0, -d))]
SHIFTS += list(product((16, -16), repeat=2))
AWAY = HIGH & (abs(FY) >= 2/64) & (abs(FX) >= 2/64)
OVERLAP = list(product(range(128, 449, 32), repeat=2))


def may_stencils(target, normal, border, center, shifts):
    """Check all trilinear neighbors, including corners with zero weight."""
    if target.shape != (640, 640, 3) or normal.shape != target.shape:
        raise ValueError("Expected 640 by 640 May L1 XYZ and unit normals")

    # The union over [-4, 4]^2 expands each 64-square perimeter tile by four.
    fit = np.zeros((640, 640), dtype=bool)
    for y, x in border:
        fit[y-4:y+68, x-4:x+68] = True
    # Cover every center tile and the half-stride repeats, for both nominal
    # and fitted placements, plus every control displacement (at most 16).
    pad = 4 + max(max(abs(y), abs(x)) for y, x in shifts)
    rows, cols = zip(*center)
    zone = np.s_[min(rows)-pad:max(rows)+64+pad, min(cols)-pad:max(cols)+64+pad]
    if fit.sum() != 131328 or fit[zone].shape != (424, 424) or fit[zone].any():
        raise ValueError("Unexpected or overlapping May fit and score regions")

    # Give each axis 16 bits. Reserve room for floor(xyz) + 1 on every axis.
    stride = np.array([1, 1 << 16, 1 << 32], dtype=np.int64)
    corners = np.array(list(product((0, 1), repeat=3))) @ stride

    def voxels(xyz):
        if not ((xyz >= 0) & (xyz < 65535)).all():
            raise ValueError("Invalid May L1 XYZ")
        origin = np.floor(xyz).astype(np.int64) @ stride
        return np.unique(origin.reshape(-1, 1) + corners)

    perimeter = voxels(target[fit])
    checks = {}
    for step in (0, -0.5, 0.5):
        used = voxels(target[zone] + step * normal[zone])
        common = np.intersect1d(perimeter, used, assume_unique=True)
        if common.size:
            raise ValueError(f"Shared May L1 voxels at normal offset {step}: {common.size}")
        checks[str(step)] = dict(count=int(used.size), overlap=int(common.size))
    return dict(collar_targets=int(fit.sum()), collar_ct=int(perimeter.size),
                envelope=int(fit[zone].size), voxels=checks)


def context(cache, spec, case, data):
    # Four controls come from the public 109-plane stack.
    # "ideal" intentionally has extra information. Give the old grid its
    # exact unrounded CT values before applying the same cubic enlargement.
    controls(case, cache, data)
    mesh = verified_manifest()[case["id"]]["meshes"]["fine"]
    bring(cache, mesh["key"] + "/", mesh["sha256"], False)
    bring(cache, "", case["grid"], False)
    first = grid(cache / mesh["key"])
    second = grid((cache / next(iter(case["grid"]))).parent)
    n, m = np.array(first.shape[:2]), np.array(second.shape[:2])
    require(n.tolist() == case["shape_fine"] and m.tolist() == case["shape_other"], "Grid shape")
    rc = np.indices((640, 640)).reshape(2, -1).T + case["origin"]
    knots = (rc + case["offset"])*STEP
    xyz, _ = chart_coordinates(knots, first)
    other, normal = chart_coordinates((knots+.5)*m/n-.5, second)
    target = (other-.5)/2
    data["stencil"] = may_stencils(target.reshape(640, 640, 3), normal.reshape(640, 640, 3),
                                   BORDER, CENTER, SHIFTS)
    old = knots*20-.5
    start, stop = np.floor(old.min(0)).astype(int)-10, np.ceil(old.max(0)).astype(int)+11
    index = np.indices(stop-start).reshape(2, -1).T + start
    points, _ = chart_coordinates((index+.5)/20, first)
    values, _ = linear_ct(points, cache/spec["scan"], case["fine"], progress=0)
    ideal = values.reshape(stop-start)
    data["ideal"] = ndimage.map_coordinates(
        ideal, (old-start).T, order=3, mode="mirror").reshape(640, 640).clip(0, 255)
    # Reuse the May blocks within this field for both half-plane samples.
    # Keys must be in the pinned list. Every actual read is checked by linear_ct.
    class Block:
        def __init__(self, path):
            self.content = path.read_bytes()

        def read_bytes(self):
            return self.content

    class Bank:
        def __init__(self):
            self.cache = {}

        def __truediv__(self, key):
            require(key.startswith("0/"), "Unlisted May level")
            file = cache/spec["other"]/"1"/key[2:]
            if key == "0/.zarray":
                return file
            if key not in self.cache:
                self.cache[key] = Block(file)
            return self.cache[key]

    raw = Bank()
    pins = {"0/"+k[2:]: v for k, v in case["high"].items()}
    top, _ = linear_ct(target+.5*normal, raw, pins, progress=0)
    bottom, _ = linear_ct(target-.5*normal, raw, pins, progress=0)
    data["midpoint"] = ((top+bottom)/2).reshape(640, 640)
    return xyz.reshape(640, 640, 3), target.reshape(640, 640, 3)


def unit(x):
    norm = np.linalg.norm(x)
    require(np.isfinite(norm) and norm > 0, "Empty band")
    return x/norm


def waves(image, shift=(0, 0), band=HIGH, tiles=CENTER):
    v = coefficients(image, tiles, band, shift).reshape(len(tiles), -1)
    return np.concatenate([v.real, v.imag], axis=1)


def match(u, v, t):
    a, b, y = [unit(x.ravel()) for x in (u, v, t)]
    return dict(fresh=float(a@y), cubic=float(b@y), delta=float((a-b)@y))


def span(columns):
    u, s, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
    return u[:, s > s[0]*1.e-8]


def geometry(scores, xyz, other, shift):
    # Remove projections onto the six coordinate functions separately in each
    # tile. This cannot exclude other kinds of geometry or resampling effects.
    raw = [waves(xyz[..., i]) for i in range(3)] + [waves(other[..., i], shift) for i in range(3)]
    result = []
    for j in range(len(CENTER)):
        q = span([col[j] for col in raw])
        block = np.column_stack([s[j] for s in scores])
        result.append(block - q @ (q.T @ block))
    return match(*np.moveaxis(np.stack(result), -1, 0))


def leakage(x, norm):
    band = fft.dctn(x.astype(float), type=2, norm="ortho", workers=1)
    fy, fx = [np.arange(n)/(2*n) for n in x.shape]
    band[np.maximum(fy[:, None], fx) > 10*STEP] = 0
    low = fft.idctn(band, type=2, norm="ortho", workers=1)
    return float(np.linalg.norm(waves(low))/norm)


def comparison(name, data, places, cases):
    case = cases[name]
    shift = tuple(case["shift"])
    fresh, cubic, target = [data[k] for k in ("fresh", "cubic", "target")]
    u, v, t = waves(fresh), waves(cubic), waves(target, shift)
    cached = {}

    def at(offset):
        key = tuple(offset)
        if key not in cached:
            cached[key] = match(u, v, waves(target, key))
        return cached[key]

    def alternate(**kwargs):
        return match(waves(fresh, **kwargs), waves(cubic, **kwargs), waves(target, shift, **kwargs))

    registered, nominal = at(shift), at((0, 0))
    for mode, value in (("zero", nominal), ("fitted", registered)):
        expected = case["controls"][mode]
        require(max(abs(value[k]-expected[k]) for k in ("fresh", "cubic")) < 1e-8, "Unexpected replay")

    q = span([unit(waves(data[k]).ravel()) for k in METHODS])
    a, y = unit(u.ravel()), unit(t.ravel())
    # One real linear combination of five controls for the entire field.
    # This is not a bound for per-tile fits or nonlinear estimators.
    extra = float((a-q@(q.T@a))@y)
    controls_by_origin = {}
    for mode, center in (("zero", (0, 0)), ("fitted", shift)):
        controls_by_origin[mode] = [at(np.add(center, s))["fresh"] for s in SHIFTS]
    same, other = [], []
    for label, record in cases.items():
        if label == name:
            continue
        lane = same if record["id"] == case["id"] else other
        lane.append(at(record["shift"])["delta"])
    require(len(same) == 2 and len(other) == 12, "Unbalanced alternatives")
    return dict(segment=case["id"], stencil=data["stencil"], registered=registered, nominal=nominal,
                square_bound=leakage(fresh, np.linalg.norm(u)), extra=extra,
                span_gap=registered["fresh"]-float(np.linalg.norm(q.T@y)),
                midpoint=match(u, v, waves(data["midpoint"], shift)),
                axes=alternate(band=AWAY), dense=alternate(tiles=OVERLAP),
                geometry=geometry((u, v, t), *places, shift), perturbed=controls_by_origin,
                same_gain=registered["delta"]-float(np.mean(same)),
                other_gain=registered["delta"]-float(np.mean(other)))


def summarize(table):
    rows = list(table.values())
    segments = sorted({row["segment"] for row in rows})
    require(len(rows) == 15 and len(segments) == 5, "Incomplete replay")

    def avg(fn, group=rows):
        return float(np.mean([fn(r) for r in group]))

    def delta(r):
        return r["registered"]["delta"]

    per_chart, dropped = {}, {}
    for seg in segments:
        selected = [r for r in rows if r["segment"] == seg]
        others = [r for r in rows if r["segment"] != seg]
        require(len(selected) == 3, "Three fields per chart required")
        per_chart[seg] = avg(delta, selected)
        dropped[seg] = dict(gain=avg(delta, others), extra=avg(lambda r:r["extra"], others))

    displacements = {k: np.mean([r["perturbed"][k] for r in rows], axis=0).tolist()
                     for k in ("zero", "fitted")}
    bound = max(means[j] for means in displacements.values()
                for j, s in enumerate(SHIFTS) if max(map(abs, s)) >= 8)
    d = avg(delta)
    fresh = avg(lambda r:r["registered"]["fresh"])
    checks = dict(positive=d > 0, sites=sum(delta(r) > 0 for r in rows) >= 11,
                  charts=sum(x > 0 for x in per_chart.values()) >= 4,
                  leave_site=min(avg(delta, rows[:j]+rows[j+1:]) for j in range(15)) > 0,
                  leave_segment=min(x["gain"] for x in dropped.values()) > 0,
                  positive_agreement=fresh > 0,
                  above_leakage=fresh > avg(lambda r:r["square_bound"]),
                  above_large_shifts=fresh > bound,
                  extra_leave_chart=min(x["extra"] for x in dropped.values()) > 0,
                  above_zero=d > avg(lambda r:r["nominal"]["delta"]),
                  same_chart_shifts=avg(lambda r:r["same_gain"]) > 0,
                  other_chart_shifts=avg(lambda r:r["other_gain"]) > 0)
    controls = {k: avg(lambda r:r[k]["delta"]) for k in ("midpoint", "axes", "dense", "geometry")}
    checks.update({k:v > 0 for k, v in controls.items()})
    return dict(gain=d, fresh=fresh, chart_gain=per_chart, omitted=dropped, control_gain=controls,
                square_bound=avg(lambda r:r["square_bound"]), largest_distant_mean=bound,
                mean_span_gap=avg(lambda r:r["span_gap"]), shifts=SHIFTS,
                fresh_at_other_positions=displacements, conditions=checks)


def evaluate(run, cache):
    blob = Path(__file__).with_name("detail-pins.json.gz").read_bytes()
    require(sha(blob) == PIN, "Source table changed")
    spec = json.loads(gzip.decompress(blob))
    rows = {}
    for name, case, data in fixed_fields(run):
        positions = context(cache, spec, case, data)
        rows[name] = comparison(name, data, positions, spec["cases"])
        print(name, rows[name]["registered"], flush=True)
    return dict(plan=spec["plan"], shifts=spec["fit"], summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new report")
    result = evaluate(args.run, args.cache)
    write_json(args.output, result)
    print(result["summary"]["conditions"])
