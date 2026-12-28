"""Read a registered crop from any complete March export made by chart_export.py.

Row and column are zero-based. The default keeps only locally complete contexts.
With --basic, keep every supported prediction. The CT plane remains unmasked.
File digests cover complete TIFFs, but only intersecting tiles are decoded.
An optional complete.json from the scoring run is checked beside registration.json.
Compare the published archive digest separately. Source checkpoints are not replayed.
"""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

import chart_export as charts
from canonical import file_hash
from read_map import _slice_tiff, crop_transform
from restore import verified_manifest
from windows import publish, require, sha, stamp

FILES = {"probability.tif": "float32", "score.tif": "uint8", "center.tif": "uint8",
         "mask.tif": "uint8", "context.tif": "uint8", "bend.tif": "uint8"}


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _pair(values):
    require(isinstance(values, (tuple, list, np.ndarray)) and np.shape(values) == (2,)
            and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values),
            "Expected an integer YX pair")
    return tuple(map(int, values))


def check_record(doc):
    """Bind the chart to this kit's segment, rendering, engine, geometry and export."""
    require(isinstance(doc, dict) and doc.get("format") == "PHerc0814 chart 1",
            "Expected registration.json from chart_export.py")
    sid = doc["segment"]
    require(sid in verified_manifest(), "Unknown PHerc0814 chart")
    ref = charts.reference(sid)
    expected = charts.registration(sid, ref["shape"])
    require(all(doc[k] == v for k, v in expected.items()) and doc["geometry"] == ref,
            "Chart registration or geometry mismatch")
    charts.check_job(doc["job"], sid, charts.pins(sid, "fine"))
    require(doc["job"]["shape"] == [109, *ref["shape"]] and _digest(doc["receipt"])
            and doc["assembly"] == file_hash(charts.__file__)
            and doc["blend"] == file_hash(charts.HERE / "assemble.py"), "Chart receipt mismatch")
    c = doc["counts"]
    keys = ("mesh", "supported", "context", "underweight", "no_slab_signal",
            "windows", "complete_windows", "touch_bend")
    require(all(type(c[k]) is int and c[k] >= 0 for k in keys)
            and c["mesh"] == ref["eligible"] == c["supported"] + c["underweight"] + c["no_slab_signal"]
            and c["supported"] > 0 and c["context"] <= min(c["supported"], ref["complete"])
            and 0 < c["windows"] <= ref["intersect"] and c["touch_bend"] == ref["touch"]
            and c["complete_windows"] <= min(c["windows"], ref["passing"]),
            "Inconsistent support counts")
    require(set(doc["files"]) == set(FILES), "Unexpected chart files")
    for name, dtype in FILES.items():
        pin = doc["files"][name]
        require(pin["dtype"] == dtype and _digest(pin["sha256"]) and _digest(pin["pixels"]),
                f"Bad TIFF receipt for {name}")


def _check_completion(root, doc):
    path = root / "complete.json"
    if not os.path.lexists(path):
        return False
    require(path.is_file() and not path.is_symlink() and path.resolve().parent == root,
            "Missing or redirected completion receipt")
    item = json.loads(path.read_bytes())
    h, w = doc["shape_yx"]
    n = item["absent_zero_blocks"]
    require(stamp(item) == doc["receipt"] and item["job"] == stamp(doc["job"])
            and item["windows"] == doc["counts"]["windows"]
            and type(n) is int and 0 <= n <= ((h+127)//128) * ((w+127)//128)
            and set(item["rows"]) == {str(y) for y in charts.starts(h)}
            and all(_digest(pin) for pin in item["rows"].values()),
            "Inconsistent completion receipt")
    return True


def read_chart(folder, start, size=(128, 128), *, basic=False):
    """Keep the original masks, plus a selected mask for the returned probability."""
    root = Path(folder).resolve(strict=True)
    require(root.is_dir(), "Expected an exported chart directory")
    for name in ("registration.json", *FILES):
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve().parent == root,
                f"Missing or redirected chart file: {name}")
    receipt = root / "registration.json"
    raw = receipt.read_bytes()
    doc = json.loads(raw)
    check_record(doc)
    completion_checked = _check_completion(root, doc)
    y, x = _pair(start)
    h, w = _pair(size)
    height, width = doc["shape_yx"]
    require(y >= 0 and x >= 0 and h > 0 and w > 0 and y+h <= height and x+w <= width,
            "Crop outside the registered chart")
    data = {k: _slice_tiff(root, doc, k, (y, x), (h, w)) for k in FILES}
    require(raw == receipt.read_bytes(), "Chart registration changed while reading")
    prob, code, center = data["probability.tif"], data["score.tif"], data["center.tif"]
    mask, ctx, bend = data["mask.tif"], data["context.tif"], data["bend.tif"]
    valid, context = mask == 255, ctx == 255
    # Full maps can exceed 130M pixels. Bound temporary storage even when the
    # caller requests the whole field. Array-level file digests are unchanged.
    for r in range(0, h, 256):
        rows = slice(r, r+256)
        v, local, p = valid[rows], context[rows], prob[rows]
        require(((mask[rows] == 0) | v).all() and ((ctx[rows] == 0) | local).all()
                and bend[rows].max() <= 4 and not (local & (~v | (bend[rows] != 0))).any(),
                "Inconsistent chart masks")
        require(0 <= p.min() <= p.max() <= 1 and not p[~v].any()
                and np.array_equal(code[rows], (p * 255).astype("u1")), "Invalid chart scores")
    counts = doc["counts"]
    for field, a in (("supported", valid), ("context", context)):
        n = int(a.sum())
        require(n <= counts[field] <= n + height*width - h*w, "Crop contradicts chart counts")
    if (h, w) == (height, width):
        require(all(sha(np.ascontiguousarray(a)) == doc["files"][k]["pixels"] for k, a in data.items()),
                "Decoded chart digest mismatch")
    selected = (valid if basic else context).copy()
    prob[~selected] = np.nan
    code[~selected] = 0
    full = np.asarray(doc["pixel_to_uv"], dtype=np.float64)
    start_yx = np.array([y, x], dtype=np.int64)
    return dict(segment=doc["segment"], volume="20260309142202", center_plane=54, example=False,
                start_yx=start_yx, global_start_yx=start_yx.copy(), origin_yx=np.zeros(2, np.int64),
                full_yx=np.array([height, width], np.int64), shape_yx=np.array([h, w], np.int64),
                step=doc["step"], offset_yx=np.array(doc["offset_yx"]),
                raster_pixel_to_uv=full, crop_pixel_to_uv=crop_transform(full, start_yx),
                probability=prob, score=code, valid=valid, context=context, selected=selected,
                center=center, bend=bend, selection="basic" if basic else "context",
                registration_sha256=sha(raw), receipt=doc["receipt"], job=stamp(doc["job"]),
                completion_checked=completion_checked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart", type=Path, help="Directory holding the six TIFFs and registration.json")
    parser.add_argument("--start", type=int, nargs=2, required=True, metavar=("ROW", "COL"))
    parser.add_argument("--size", type=int, nargs=2, default=(128, 128), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--basic", action="store_true", help="Use mask.tif instead of context.tif")
    parser.add_argument("--save", type=Path, required=True, help="New .npz outside the chart directory")
    parser.add_argument("--coordinates", type=Path, metavar="RESTORED",
                        help="Return March and August XYZ using the corrected mesh pair")
    parser.add_argument("--section", type=Path, metavar="CT_ROOT",
                        help="Also read a 65 by 65 March raw XY slice at the middle pixel")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reader-maps", type=Path, nargs=2, metavar=("MAP28","MAP29"),
                       help="Also return nearest supported August scores from both Reader folders")
    group.add_argument("--reader-store", type=Path, help="Read August scores from a native object store")
    args = parser.parse_args(argv)
    if (args.reader_maps or args.reader_store or args.section) and not args.coordinates:
        parser.error("--coordinates is required for raw and Reader lookups")
    try:
        out = args.save
        require(out.suffix.lower() == ".npz" and not os.path.lexists(out)
                and not out.resolve().is_relative_to(args.chart.resolve(strict=True)),
                "Use a new .npz outside the chart directory")
        crop = read_chart(args.chart, args.start, args.size, basic=args.basic)
        if args.coordinates:
            import coordinates
            crop.update(coordinates.locate_chart(crop,args.coordinates))
            if args.section:
                crop.update(coordinates.section(crop,args.section))
            if args.reader_maps or args.reader_store:
                crop.update(coordinates.reader(crop,args.reader_store,maps=args.reader_maps,
                                               restored=args.coordinates))
        out.parent.mkdir(parents=True, exist_ok=True)
        publish(out, lambda stream: np.savez_compressed(stream, **crop))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Chart read stopped: {exc}\n")
    print(crop["segment"], crop["selection"], int(crop["selected"].sum()), "selected of",
          crop["selected"].size, out)


if __name__ == "__main__":
    main()
