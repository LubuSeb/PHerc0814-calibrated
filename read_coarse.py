"""Read a registered Reader crop from an unedited to_store.py output.

Python 3.11+, NumPy and Villa's vc_object_store binding. No source CT, TIFFs
or model required. Only the small XYZ grid and requested map rectangles are
decoded. --check-store also streams the entire database for a byte check.
Grid XYZ is the original T2 surface in native voxels. The signed model
center offset is separate. Unsupported probabilities are NaN.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

VOLUME = "20250804134230"
PITCH = 9.362
# SHA256 of the original T2 x/y/z planes interleaved as [y,x,3], little-endian f32.
XYZ = {
    "20250928235954": "f5292661af5b289b32c4ea34fb867d302000a4092f70a15c1bd5562c1e05a19b",
    "20260225160055": "6988aadf2393aac79c24cd8127664f07797d1dcad7680fa7900b808158975811",
    "20260226110425": "ef8bbd5c4c2c2de4b3ef4e5d5980c925f4c1094749aa98b676e4a0a36c5cdc4f",
    "20260226113324": "4f4c2f571c43532d01e7988cac3a93cdee687d6315d62e6f153c575fbcc1853a",
    "20260226121302": "fc9861d17863bdeebcd588fb74032895448246e3baeb1efe268c6707a9bc9ec0",
    "20260226123353": "3a2253c966d01938596749aafb305b09d229febc4ae9d0e19ea1c9b0d870f263",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_crop(folder, segment, phase, box=None, check_store=False):
    """box is (top, left, height, width) in zero-based full 9.362 um pixels."""
    from vc_object_store import ObjectStore

    root = Path(folder)
    index = json.loads((root / "index.json").read_bytes())
    rows = [r for r in index["surfaces"] if r["segment"] == segment and r["kind"] == "coarse"]
    require(segment in XYZ and len(rows) == 1 and phase in (28, 29), "Select one coarse chart and phase")
    row, = rows
    uid = row["uuid"]
    shape = [20 * n for n in row["grid_yx"]]
    if box is None:
        box = shape[0]//2 - 64, shape[1]//2 - 64, 128, 128
    y, x, h, w = box
    require(min(y, x) >= 0 and min(h, w) > 0 and y+h <= shape[0] and x+w <= shape[1], "Outside map")

    prob, support = (f"reader{phase}_{role}" for role in ("prob", "support"))
    pins = row["channels"]
    require(prob in pins and support in pins, f"Import this chart's {phase}-plane Reader result first")
    rel = f"registrations/{uid}-reader{phase}.json"
    raw = (root / rel).read_bytes()
    reg = json.loads(raw)
    offset = 4.681 if phase == 28 else 0.
    require(reg["segment"] == segment and reg["mode"] == ("coarse28" if phase == 28 else "coarse")
            and reg["volume"] == VOLUME and reg["shape_yx"] == shape
            and reg["zero_based_mesh"] == "(pixel_yx + 0.5) / 20" and reg["nominal_pitch_um"] == PITCH
            and reg["planes"] == [6, 23] and reg["stack_center_index"] == (phase-1)/2
            and reg["direction"] == "forward on flipped render" and reg["plane_interval"] == "half-open"
            and reg["input_center_index"] == 14 and reg["input_center_offset_um"] == offset
            and reg["positive_axis"] == "along the flipped normal", "Wrong Reader registration")
    for key, name in ((prob, "probability_u16.tif"), (support, "mask.tif")):
        pin = pins[key]
        require(pin["record"] == rel and pin["registration"] == hashlib.sha256(raw).hexdigest()
                and pin["pixels"] == reg["files"][name]["pixels"], "Mismatched sidecar")

    path = root / index["store"]
    if check_store:
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == index["sha256"]
                    and not Path(str(path)+"-wal").exists(), "Use the original closed store")
    with ObjectStore.open(str(path), read_only=True) as db:
        obj = db.object(uid)
        geo = db.current_geometry(uid)
        require(obj and not obj["retired"] and obj["meta"]["coordinates"] == row["coordinates"]
                == {"volume_uuid": VOLUME, "scale_factor": 1}, "Wrong CT frame")
        require(geo and geo["object_uuid"] == uid and geo["coordinate_system"] == "source_xyz"
                and list(geo["grid_origin"]) == [0, 0] and geo["attributes"]["scale"] == row["scale"]
                == [PITCH / (20*PITCH)]*2, "Wrong geometry")
        rev = geo["uuid"]
        arrays = {a["name"]: a for a in geo["arrays"]}
        require(set(arrays) == {"points", *pins}, "Store channels changed")
        for key, dtype, dims in (("points", "<f4", [*row["grid_yx"], 3]),
                                 (prob, "<u2", shape), (support, "|u1", shape)):
            require(arrays[key]["dtype"] == dtype and list(arrays[key]["shape"]) == dims, f"Wrong {key} layout")
        points = db.read_geometry_array(rev, "points")
        require(hashlib.sha256(points).hexdigest() == XYZ[segment], "Geometry changed")
        grid = np.frombuffer(points, "<f4").reshape(*row["grid_yx"], 3)
        score = np.frombuffer(db.read_geometry_rectangle(rev, prob, *box), "<u2").reshape(h, w)
        mask = np.frombuffer(db.read_geometry_rectangle(rev, support, *box), "u1").reshape(h, w)

    # In these six pinned runs the 17-plane CT support equals the valid quad interiors.
    v = grid[..., 0] != -1
    cells = np.pad(v[1:, 1:] & v[1:, :-1] & v[:-1, 1:] & v[:-1, :-1], ((0, 1), (0, 1)))
    valid = cells[(np.arange(y, y+h)//20)[:, None], (np.arange(x, x+w)//20)[None, :]]
    require(np.array_equal(mask, valid*255) and not score[~valid].any(), "Support disagrees with geometry")
    probability = score.astype("f") / np.float32(65535)
    probability[~valid] = np.nan
    return dict(segment=segment, uuid=uid, phase=phase, volume_uuid=VOLUME, origin_yx=np.array([y, x]),
                nominal_pitch_um=PITCH, offset_um_along_flipped_normal=offset,
                knot_y=(np.arange(y, y+h)+.5)/20, knot_x=(np.arange(x, x+w)+.5)/20,
                probability=probability, valid=valid, grid_xyz_voxels=grid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Directory containing index.json and registrations/")
    p.add_argument("segment", choices=XYZ)
    p.add_argument("phase", type=int, choices=(28, 29))
    p.add_argument("--box", type=int, nargs=4, metavar=("Y", "X", "H", "W"))
    p.add_argument("--check-store", action="store_true")
    p.add_argument("--save", type=Path, help="New NPZ with probabilities, validity, grid and registration")
    args = p.parse_args()
    result = read_crop(args.folder, args.segment, args.phase, args.box, args.check_store)
    print(args.segment, args.phase, result["origin_yx"], result["probability"].shape,
          "supported", int(result["valid"].sum()), "offset_um", result["offset_um_along_flipped_normal"])
    if args.save:
        with args.save.open("xb") as f:
            np.savez_compressed(f, **result)
