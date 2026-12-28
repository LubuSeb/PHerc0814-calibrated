"""Use a registered March display TIFF as a local Scan-bridge activity key.

Called only by replay_bridge.py with --chart-key. The original measurements
retain their original reference. No file in the upstream checkout changes.
"""
import json
from pathlib import Path
import zlib

import numpy as np
from scipy import ndimage as ndi
import tifffile

from canonical import file_hash
from check_bridge import complete, cumulative
import find_point
from read_chart import _check_completion, check_record
from restore import sha
from windows import require

INDEX = "caeff92f06f1c9564a5d6443edf8686017d75aa01b354893bc31e17f7fc6b43f"
SIDE = 384
NEED = 7373


def manifest():
    data = Path(__file__).with_name("chart-keys.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == INDEX, "Unexpected chart key inventory")
    return json.loads(data)


def inputs(folder, sid, spec):
    root = Path(folder).resolve(strict=True)
    require(root.is_dir(), "Use a chart maps directory or an extracted key directory")
    for item in ("registration.json", "complete.json", "score.tif", "mask.tif", "context.tif"):
        p = root / item
        require(p.is_file() and not p.is_symlink() and p.resolve().parent == root,
                f"Missing or redirected key input {item}")
    reg = (root / "registration.json").read_bytes()
    require(sha(reg) == spec["registration"], "Wrong segment or chart registration")
    doc = json.loads(reg)
    check_record(doc)
    require(doc["segment"] == sid and _check_completion(root, doc), "Use a complete March chart")
    result = []
    for name in ("score.tif", "mask.tif", "context.tif"):
        p = root / name
        rec = doc["files"][name]
        require(file_hash(p) == rec["sha256"], f"Wrong file for {sid} {name}")
        a = tifffile.imread(p, maxworkers=1)
        require(a.dtype == np.uint8 and list(a.shape) == doc["shape_yx"]
                and sha(a.tobytes()) == rec["pixels"], f"Wrong pixels in {name}")
        if name != "score.tif":
            require(((a == 0) | (a == 255)).all(), "Bad binary mask")
            a = a != 0
        result.append(a)
    score, valid, context = result
    require(not (context & ~valid).any() and not score[~valid].any(), "Inconsistent support")
    return score, valid, context


def footprint(p, size):
    """Integer contributors to an even four-pixel box followed by linear interpolation."""
    require(p.ndim == 1 and np.isfinite(p).all() and p.min() >= 0 and p.max() <= size - 1,
            "Reference outside the fine grid")
    # At origin zero each box includes offsets -2, -1, 0, 1. When the
    # position is fractional the upper neighbor also contributes. At a
    # reflected edge all reflected positions already occur in the box.
    return np.maximum(0, np.floor(p).astype(int) - 2), np.minimum(size, np.ceil(p).astype(int) + 2)


def coordinates(axes, shape, corrected=False):
    pos = []
    for axis, n in zip(axes, shape, strict=True):
        m = len(axis["nearest"])
        ratio = n / m
        require(round(ratio) == 4 and len(axis["original"]) == n, "Unexpected chart ratio")
        # Key.at maps by the shape ratio. The optional control places the
        # centroid of the even box at the registered (fractional) center.
        p = axis["fractional"] + .5 if corrected else (np.arange(m) + .5) * ratio - .5
        pos.append(p)
    return pos


def covered(mask, positions):
    """Require every contributing source pixel, including interpolation neighbors."""
    (top, bottom), (left, right) = [footprint(p, n) for p, n in zip(positions, mask.shape, strict=True)]
    left, right = left[None], right[None]
    result = np.empty((len(top), left.size), bool)
    for start in range(0, len(top), 64):
        a, b = top[start:start + 64, None], bottom[start:start + 64, None]
        lo = int(a.min())
        q = cumulative(mask[lo:int(b.max())])
        total = q[b-lo, right] - q[a-lo, right] - q[b-lo, left] + q[a-lo, left]
        result[start:start + 64] = total == (b-a) * (right-left)
    return result


def filtered(codes, positions):
    """Whole-field version of the upstream key resampling. Check against Key.at below."""
    rows, cols = positions
    out = np.empty((len(rows), len(cols)), np.float32)
    for start in range(0, len(rows), 96):
        p = rows[start:start + 96]
        lo, hi = max(0, int(p.min()) - 8), int(np.ceil(p.max())) + 9
        data = ndi.uniform_filter(codes[lo:hi].astype(np.float32) / 255, (4, 4))
        at = np.meshgrid(p - lo, cols, indexing="ij")
        out[start:start + 96] = ndi.map_coordinates(data, at, order=1, mode="nearest")
    return out


def counts(active, origins):
    i, j = origins.T
    h, w = active.shape
    require(i.min() >= 0 and j.min() >= 0 and i.max() + SIDE <= h and j.max() + SIDE <= w,
            "Candidate out of bounds")
    s = cumulative(active)
    return s[i+SIDE, j+SIDE] - s[i, j+SIDE] - s[i+SIDE, j] + s[i, j]


def summarize(n, origins, missing=None):
    passed = n >= NEED
    indices = np.flatnonzero(passed[:200])
    first = int(indices[0]) if len(indices) else None
    d = dict(passing=int(passed.sum()), passing_first_200=len(indices), maximum=int(n.max()),
             first=None if first is None else origins[first].tolist(),
             rank=None if first is None else first+1, active=None if first is None else int(n[first]))
    if missing is not None:
        ambiguous = ~passed & (n + missing >= NEED)
        d.update(incomplete_first_200=int(np.count_nonzero(missing[:200])),
                 ambiguous_first_200=int(ambiguous[:200].sum()))
    return d


def paired(a, b):
    """Compare the same first 200 origins in their original order, including all failures."""
    x, y = a[:200] >= NEED, b[:200] >= NEED
    return dict(both=int((x & y).sum()), historical_only=int((x & ~y).sum()),
                fresh_only=int((~x & y).sum()), neither=int((~x & ~y).sum()))


def portion(data, pos):
    y, x = pos
    return data[y:y+SIDE, x:x+SIDE]


def evaluate(ink, key, grid, row, sid, source, spec):
    """Run the original selector and compare both keys at the same candidate origins."""
    require(ink.SIDE == SIDE and row["step"] == 20 and row["restored"], "Expected the restored T2 grid")
    shape = tuple(v * 20 for v in grid.shape[:2])
    old = key.a
    require(old.shape == shape and old.dtype == np.uint8 and tuple(key.shape) == shape,
            "Historical key must index the original grid exactly")
    score, valid, context = inputs(source, sid, spec)
    seed = [2026, zlib.crc32(row["name"].encode())]
    candidates = complete(np.isfinite(grid[..., 0]), 21)
    origins = np.random.default_rng(seed).permutation(candidates) * 20
    # Keep upstream discovery and its per-candidate filtering out of the
    # data products. Replace only the explicitly selected TIFF in memory.
    key.a = score
    hit = ink.spot(grid, 20, key, np.random.default_rng(seed))
    chosen = list(hit) if hit else None
    axes = find_point.axes(sid)
    archive, _ = find_point.domain(sid)
    native = coordinates(axes, score.shape)
    field = filtered(score, native)
    supported = covered(valid, native)
    interior = covered(context, native)
    joint = interior & archive
    control = old[np.ix_(*(a["original"] for a in axes))]
    expanded = filtered(control, native)
    del control
    moved = filtered(score, coordinates(axes, score.shape, True))
    nearest = np.ix_(*(a["nearest"] for a in axes))
    point = score[nearest] >= 128
    historical, fresh = old >= 128, field > .5
    support = {"support": supported, "context": interior, "common": joint}
    missing = {name: counts(~mask, origins) for name, mask in support.items()}
    active = dict(historical=historical, fresh=fresh, repeated=expanded > .5,
                  registered_box=moved > .5, nearest_code=point,
                  historical_common=historical & joint, **{k: fresh & m for k, m in support.items()})
    n = {name: counts(mask, origins) for name, mask in active.items()}
    outcomes = {k: summarize(v, origins, missing.get("common" if k == "historical_common" else k))
                for k, v in n.items()}
    require(outcomes["historical"]["first"] == row["after"] and
            chosen == outcomes["fresh"]["first"] == spec["first"], "Unexpected key selection")
    require(len(origins) >= 200, "Too few complete origins")
    # Verify the full-field evaluation against direct calls on every
    # chosen, geometry-only and boundary candidate. No changes to spot.
    examples = {}
    check = [row["geometry"], *[v["first"] for v in outcomes.values()], *origins[[0, 199, -1]].tolist()]
    for pos in check:
        if pos is None:
            continue
        label = "-".join(map(str, pos))
        if label in examples:
            continue
        window = key.at(*pos, SIDE, SIDE)
        require(np.array_equal(window, portion(field, pos)), "Upstream key resampling differs")
        item = {name: int(portion(mask, pos).sum()) for name, mask in active.items()}
        for name, mask in support.items():
            inside = portion(mask, pos)
            item[name + "_available"] = int(inside.sum())
            item[name + "_core"] = int(inside[32:-32, 32:-32].sum())
        item["pixel_sha256"] = sha(window.tobytes())
        examples[label] = item
    answer = key.at(*chosen, SIDE, SIDE) if chosen else None
    require((sha(answer.tobytes()) if chosen else None) == spec["answer"], "Wrong new key values")
    table = {k: v[:200].tolist() for k, v in n.items()}
    table.update({k + "_missing": v[:200].tolist() for k, v in missing.items()})
    table["origin_yx"] = origins[:200].tolist()
    record = dict(registration=spec["registration"], historical_tiff=row["key"][2],
                  shape=list(shape), fine_shape=list(score.shape), seed=seed, complete=len(origins),
                  samples=SIDE*SIDE, needed=NEED, outcomes=outcomes, first_200=table,
                  paired=paired(n["historical"], n["fresh"]),
                  paired_common=paired(n["historical_common"], n["common"]), examples=examples)
    return chosen, answer, record


def change_reference(ink, key, grid, row, sid, source, meta):
    """Add the pinned CT blocks used by the new selection without changing previous pins."""
    from replay_bridge import EXPECTED
    info = manifest()
    require(info["snapshot"] == EXPECTED, "The two input inventories refer to different revisions")
    spec = info["rows"][sid]
    pos, answer, record = evaluate(ink, key, grid, row, sid, source, spec)
    if pos:
        blocks = spec["blocks"]
        if isinstance(blocks, str):
            require(blocks in ("after", "geometry") and pos == row[blocks], "Wrong CT replay field")
            blocks = row[blocks + "_blocks"]
        for scan, data in info["extra"].items():
            for kind in ("index", "pixels"):
                dest = meta["scans"][scan][kind]
                for path, digest in data[kind].items():
                    require(dest.setdefault(path, digest) == digest, "Conflicting CT block pins")
        row = dict(row, after_blocks=blocks)
    return row, pos, answer, record


def comparison(a, b, mask):
    """Pearson correlation in the common interior. Never give a constant map a score."""
    require(a.shape == b.shape == mask.shape == (SIDE, SIDE) and mask.dtype == bool,
            "Inconsistent fields for a registered comparison")
    keep = np.zeros_like(mask)
    keep[32:-32,32:-32] = mask[32:-32,32:-32]
    x, y = [z[keep].astype(float) for z in (a, b)]
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite comparison value")
    r = None
    if len(x) and min(x.std(), y.std()) > 1e-6:
        r = float(np.corrcoef(x, y)[0,1])
    return dict(samples=int(x.size), pearson=r)


def registered(folder, sid, pos, answer, outputs):
    """Hold the selected field fixed. Use both March predictions on one support."""
    from read_chart import read_chart
    mapped = []
    for p, axis in zip(pos, find_point.axes(sid), strict=True):
        indices = axis["nearest"][p:p+SIDE]
        require(len(indices) == SIDE and (np.diff(indices)>0).all()
                and np.array_equal(axis["original"][indices], np.arange(p,p+SIDE)),
                "Cannot recover the reference field on this chart")
        mapped.append(indices)
    base = [int(a[0]) for a in mapped]
    shape = [int(a[-1]-a[0])+1 for a in mapped]
    crop = read_chart(folder, base, shape, basic=True)
    require(crop["segment"] == sid and crop["completion_checked"] and
            crop["registration_sha256"] == manifest()["rows"][sid]["registration"],
            "Expected the complete registered chart for the selected segment")
    indices = np.ix_(*(a-a[0] for a in mapped))
    fresh = crop["probability"][indices]
    groups = {}
    archive, _ = find_point.domain(sid)
    for kind in ("valid", "context", "common"):
        if kind == "common":
            mask = crop["context"][indices] & portion(archive,pos)
        else:
            mask = crop[kind][indices]
        pairs = {k: dict(archive=comparison(scores, answer, mask), fresh=comparison(scores, fresh, mask))
                 for k, scores in outputs.items()}
        pairs["cross"] = comparison(answer, fresh, mask)
        groups[kind] = pairs
    return dict(registration=crop["registration_sha256"], score=sha(fresh.tobytes()), groups=groups)
