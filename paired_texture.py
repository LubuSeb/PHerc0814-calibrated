"""Check corresponding CT texture on 18 March archive and calibrated August T2 fields.

Use the kit's preview dependencies. Example:
python paired_texture.py --august evidence/paired-august.npz --cache inputs --fetch --output texture.json

Instead of the small sample, --august can name a directory containing the six
PHerc0814-<id>-depth29 ZIPs or their extracted folders. Only --fetch accesses
the network, for up to 18 historical March blocks. No model or labels are used.
"""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from archive_center import reference
from check_order import pins
from read_stack import crop
from render import cache_file
from stackcheck import require, sha
from windows import publish


# Fixed level-zero tile indices, row first. Selection used geometry and file
# availability. Start near the mean valid vertex and greedily add two distant
# tiles on each chart. All tiles are 128 x 128 on the common nominal grid.
TILES = {
    "20250928235954": ((8, 12), (5, 25), (16, 2)),
    "20260225160055": ((9, 9), (17, 12), (7, 17)),
    "20260226110425": ((8, 13), (3, 26), (16, 2)),
    "20260226113324": ((8, 13), (4, 27), (15, 2)),
    "20260226121302": ((8, 13), (4, 27), (15, 2)),
    "20260226123353": ((7, 15), (9, 31), (1, 2)),
}
ZERO = (0, 0, 0)
OFFSETS = tuple(product(range(-2, 3), range(-3, 4), range(-3, 4)))
NEIGHBORS = {
    "up": (0, -1, 0), "down": (0, 1, 0), "left": (0, 0, -1),
    "right": (0, 0, 1), "minus_depth": (-1, 0, 0), "plus_depth": (1, 0, 0),
}


def select_tiles(restored, sid):
    """Repeat the geometry and archive availability rule on restored meshes."""
    from coordinates import grid_at

    live = np.all(grid_at(restored, sid, "fine") >= 0, axis=-1)
    other = np.all(grid_at(restored, sid, "coarse") >= 0, axis=-1)
    require(np.array_equal(live, other), "Different paired mesh support")
    archive = reference(sid)
    (_, height, width), hashes = pins(sid, "coarse")
    empty = sha(bytes(29 * 128**2))
    possible = []
    for y, x in product(range(height//128), range(width//128)):
        origin = np.array([y, x]) * 128
        # Both endpoints of every bilinear cell, plus two extra mesh vertices.
        low = origin//20 - 2
        high = (origin+127)//20 + 3
        if np.any(low < 0) or np.any(high >= live.shape):
            continue
        if not live[low[0]:high[0]+1, low[1]:high[1]+1].all():
            continue
        if f"0/0/{y}/{x}" not in archive["keys"] or hashes[y*((width+127)//128)+x] == empty:
            continue
        possible.append((y, x))
    require(len(possible) >= 3, "Too few complete tiles")
    center = (20 * np.argwhere(live).mean(axis=0) - 63.5) / 128
    chosen = [min(possible, key=lambda tile: float(np.sum((center-tile)**2)))]

    def distance(tile):
        y, x = tile
        return min((y-r)**2 + (x-c)**2 for r, c in chosen)

    for _ in range(2):
        chosen.append(max(possible, key=distance))
    return tuple(chosen)


def depth_weights():
    """Average piecewise constant March layers over nine August depth bins."""
    ratio = 9.362 / 2.399
    plane = np.arange(109) - 54
    center = np.arange(-4, 5)[:, None] * ratio
    lower = np.maximum(plane - 0.5, center - ratio / 2)
    upper = np.minimum(plane + 0.5, center + ratio / 2)
    weights = np.maximum(upper - lower, 0.0) / ratio
    require(np.max(np.abs(weights.sum(axis=1) - 1)) < 1e-14 and
            np.allclose(weights, weights[::-1, ::-1]), "Invalid depth bins")
    return weights


def masks():
    """Disjoint chart samples, including all shifts and the Gaussian stencil."""
    collar = np.zeros((128, 128), bool)
    collar[5:123, 5:123] = True
    collar[21:107, 21:107] = False
    center = np.zeros_like(collar)
    center[32:96, 32:96] = True
    # Maximum per-axis reach is 3 offset pixels plus 2 filter pixels.
    require(not np.any(ndimage.maximum_filter(collar, 11) &
                       ndimage.maximum_filter(center, 11)), "Fit and center overlap")
    return np.nonzero(collar), np.nonzero(center)


def highpass(a):
    smooth = ndimage.gaussian_filter(a, sigma=1, radius=2, axes=(1, 2), mode="nearest")
    return a - smooth


def prepare(march, august):
    for image, depth in ((march, 109), (august, 29)):
        require(image.shape == (depth, 128, 128) and image.dtype == np.uint8 and
                np.all(image.any(axis=0)), "Unexpected input shape, type or blank column")
    matched = np.einsum("kd,dyx->kyx", depth_weights(), march)
    # August 10..18 about plane 14, with two more planes on either side.
    return highpass(matched), highpass(august[8:21].astype(float))


def unit(values):
    flat = np.asarray(values, dtype=float).ravel()
    centered = flat - flat.mean()
    magnitude = math.sqrt(float(np.einsum("i,i->", centered, centered)))
    require(magnitude > 0, "Empty or constant comparison")
    return centered / magnitude


def correlations(march, august, region, offsets):
    """Signed Pearson correlation across all nine planes at each offset."""
    y, x = region
    fixed = unit(march[:, y, x])
    scores = {}
    for z, dy, dx in offsets:
        other = unit(august[2+z:11+z, y+dy, x+dx])
        scores[z, dy, dx] = float(np.einsum("i,i->", fixed, other))
    return scores


def best(scores, candidates):
    return min(candidates, key=lambda p: (-scores[p], sum(v*v for v in p), p))


def compare(march, august, *, controls):
    collar, center = masks()
    fit = correlations(march, august, collar, OFFSETS)
    choices = {
        "full": best(fit, OFFSETS),
        "lateral": best(fit, (p for p in OFFSETS if p[0] == 0)),
        "depth": best(fit, (p for p in OFFSETS if p[1:] == (0, 0))),
    }
    # Freeze all three perimeter fits before looking at the center.
    requested = OFFSETS if controls else {ZERO, *choices.values()}
    scores = correlations(march, august, center, requested)
    result = dict(zero=scores[ZERO], collar_zero=fit[ZERO])
    for name, pos in choices.items():
        result[name] = dict(lag_zyx=list(pos), collar=fit[pos], center=scores[pos],
                            boundary=abs(pos[0]) == 2 or max(map(abs, pos[1:])) == 3)
    if controls:
        # Descriptive upper bounds. Each alternative gets to pick its own best
        # nonzero offset on the scored center. None is used to align an image.
        result["neighbors"] = {name: scores[p] for name, p in NEIGHBORS.items()}
        sets = {
            "lateral4": [p for p in NEIGHBORS.values() if p[0] == 0],
            "lateral48": [p for p in OFFSETS if p != ZERO and p[0] == 0],
            "depth2": [p for p in NEIGHBORS.values() if p[0] != 0],
            "depth4": [p for p in OFFSETS if p != ZERO and p[1:] == (0, 0)],
            "any244": [p for p in OFFSETS if p != ZERO],
        }
        maxima = {}
        for name, candidates in sets.items():
            pos = best(scores, candidates)
            maxima[name] = dict(lag_zyx=list(pos), center=scores[pos])
        result["center_max"] = maxima
    return result


def march_tile(cache, archive, tile, fetch):
    key = f"0/0/{tile[0]}/{tile[1]}"
    root = cache / archive["prefix"]
    expected = archive["keys"][key]
    if fetch:
        cache_file(root, key, expected, archive["prefix"])
    with (root / key).open("rb") as stream:
        raw = stream.read(109*128*128 + 1)
    require(len(raw) == 109*128*128 and sha(raw) == expected, f"Wrong March tile {key}")
    return np.frombuffer(raw, np.uint8).reshape(109, 128, 128)


def august_tiles(source, sid):
    """Verify each chosen August tile against the kit's ordered depth hashes."""
    shape, digests = pins(sid, "coarse")
    require(shape[0] == 29 and reference(sid)["shape"] == [109, *shape[1:]],
            "Expected the centered August phase and the matching March canvas")
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            require(sorted(data.files) == sorted(TILES), "Expected six August sample arrays")
            images = data[sid]
    else:
        folder = source / f"PHerc0814-{sid}-depth29"
        package = folder.with_suffix(".zip")
        require(folder.is_dir() != package.is_file(), f"Provide one depth29 archive or folder for {sid}")
        images = []
        for y, x in TILES[sid]:
            result = crop(folder if folder.is_dir() else package, [128*y, 128*x], [128, 128])
            require(result["segment"] == sid and result["mode"] == "coarse",
                    "Incorrect August segment or phase")
            images.append(result["depth_zyx"])
        images = np.stack(images)
    require(images.dtype == np.uint8 and images.shape == (3, 29, 128, 128),
            "Wrong sample dimensions")
    for image, (y, x) in zip(images, TILES[sid]):
        index = y * ((shape[2]+127)//128) + x
        require(sha(image.tobytes()) == digests[index], f"Wrong August tile for {sid} at {y},{x}")
    return images

def summary(rows):
    def mean(values):
        return math.fsum(values) / len(rows)

    matched = [row["matched"] for row in rows]
    wrong = [row["wrong"] for row in rows]
    averages = {}
    for kind, records in (("matched", matched), ("wrong", wrong)):
        stats = {"zero": mean(r["zero"] for r in records)}
        for fit in ("full", "lateral", "depth"):
            stats[fit] = dict(center=mean(r[fit]["center"] for r in records),
                              moved=sum(any(r[fit]["lag_zyx"]) for r in records),
                              boundary=sum(r[fit]["boundary"] for r in records))
        averages[kind] = stats
    maxima = {}
    for key in matched[0]["center_max"]:
        pairs = [(r["zero"], r["center_max"][key]["center"]) for r in matched]
        maxima[key] = dict(mean=mean(b for a, b in pairs),
                           zero_better=sum(a > b for a, b in pairs),
                           ties=sum(a == b for a, b in pairs))
    return dict(n=len(rows), **averages, center_max=maxima)


def run(august, cache, fetch=False):
    rows = []
    by_chart = {}
    for sid, tiles in TILES.items():
        archive = reference(sid)
        stack = august_tiles(august, sid)
        starts = [[128*y, 128*x] for y, x in tiles]
        pairs = [prepare(march_tile(cache, archive, tile, fetch), image)
                 for tile, image in zip(tiles, stack)]
        for idx, (m, a) in enumerate(pairs):
            j = (idx+1) % len(pairs)
            rows.append(dict(segment=sid, start_yx=starts[idx], wrong_start_yx=starts[j],
                             matched=compare(m, a, controls=True),
                             wrong=compare(m, pairs[j][1], controls=False)))
        by_chart[sid] = summary(rows[-len(tiles):])
    return dict(summary=summary(rows), per_chart=by_chart, fields=rows,
                grids="Historical March 109 and calibrated August T2 29. Nominal 9.362 um grid.",
                metric="Signed correlation on nine high-pass planes over the central 64 by 64 pixels.",
                lags="Add [depth, row, column] to the August address. A negative row is up.",
                controls="Fit on perimeter only. Center maxima are post hoc comparisons against zero.",
                limits="Exploratory CT texture on one scroll. No independent landmarks or ink labels.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--august", type=Path, required=True,
                        help="Sample NPZ or directory of six depth29 ZIPs or extracted folders")
    parser.add_argument("--cache", type=Path, required=True, help="March archive mirror or cache")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing March blocks (30.66 MiB total)")
    parser.add_argument("--restored", type=Path, help="Also check the tile selection from the mesh pairs")
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file")
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new output file")
    if args.restored:
        for sid, tiles in TILES.items():
            require(select_tiles(args.restored, sid) == tiles, f"Different selection for {sid}")
    report = run(args.august, args.cache, args.fetch)
    body = (json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    publish(args.output, lambda f: f.write(body))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

