"""Carry only the six repaired August T2 meshes to the December reconstruction.

The paired March folders are deliberately excluded. No volume download,
registration fit or inference is performed. See docs/BRIDGE.md.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile

from replay_bridge import manifest, verified_subset
from windows import publish, require, sha

ENTRY = "scan_bridge/__main__.py"
ENTRY_SHA = "96f525ef121a49bc4dc3844d30feeb0cec0df7857baeb5ec83750588a7eabb65"
AUGUST = "20250804134230"
DECEMBER = "20261223201937"
# x,y,z from the two level-zero headers pinned by SHA-256 in bridge-replay.json.
LIMITS = {AUGUST: (5784, 5784, 19390), DECEMBER: (5787, 5787, 19981)}
FILES = {"x.tif", "y.tif", "z.tif", "meta.json"}


def name(sid, volume):
    return f"{sid}-on-{volume}-9.362um-t2.tifxyz"


def read_grid(folder, volume):
    require(not folder.is_symlink() and folder.is_dir()
            and {f.name for f in folder.iterdir()} == FILES,
            f"Expected exactly one four-file T2 mesh at {folder}")
    require(all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
            "Use ordinary local files")
    grid = np.stack([tifffile.imread(folder / f"{a}.tif", maxworkers=1) for a in "xyz"], axis=-1)
    require(grid.dtype == np.float32 and grid.ndim == 3, "Expected float32 XYZ maps")
    live = (grid >= 0).all(-1)
    require(live.any() and np.all(grid[live] < LIMITS[volume]) and np.all(grid[~live] == -1),
            "Bad or out-of-volume points")
    meta = json.loads((folder / "meta.json").read_bytes())
    require(len(meta["scale"]) == 2 and all(1 / k == 20 for k in meta["scale"]),
            "Unexpected scale for a calibrated T2 surface")
    return grid.astype(float), live, meta


def prepare(source, sid, row, target):
    folder = source / sid / name(sid, AUGUST)
    require(Path(row["path"]).name == folder.name and row["restored"], "Wrong source volume")
    tool_input = target / folder.name
    tool_input.mkdir()
    for f in sorted(FILES):
        body = (folder / f).read_bytes()
        digest = row["restored"] if f == "meta.json" else row["files"][f][1]
        require(sha(body) == digest, f"Original mesh or unrecognized file at {folder / f}")
        with (tool_input / f).open("xb") as file:
            file.write(body)
    return read_grid(tool_input, AUGUST)


def inspect(destination, original, matrix, src, dst):
    """Check all coordinates against the published December-to-August matrix."""
    old, valid, before = original
    new, live, after = read_grid(destination, DECEMBER)
    require(np.array_equal(valid, live), "Live support changed")
    x, y = old[valid], new[live]
    # Solve the forward relation independently. The CLI uses the inverse matrix.
    expected = np.linalg.solve(matrix[:, :3], (x - matrix[:, 3]).T).T
    require(np.array_equal(expected.astype("f4"), y), "Unexpected carried positions")
    back = y @ matrix[:, :3].T + matrix[:, 3]
    error = float(abs(back - x).max())
    require(error <= 0.0011, "Excessive coordinate round-trip error")
    record = after["carried"]
    require(record["from_volume"] == src and record["to_volume"] == dst
            and np.allclose(np.array(record["matrix"]) @ np.vstack([matrix, [0, 0, 0, 1]]),
                            np.eye(4)[:3], rtol=0, atol=1e-10),
            "Wrong scan direction or matrix in metadata")
    bbox = np.stack([expected.min(0), expected.max(0)])
    require(after["uuid"] == destination.stem
            and np.allclose(after["bbox"], bbox, rtol=0, atol=1e-9)
            and after == dict(before, carried=record, bbox=after["bbox"], uuid=destination.stem),
            "Unexpected carried metadata")
    return dict(shape=list(live.shape), live=int(live.sum()), max_roundtrip_voxels=error,
                scale=after["scale"], support=sha(live.tobytes()), xyz=sha(new.astype("<f4").tobytes()))


def run(upstream, restored, output, verify, work):
    data = manifest()
    rows = {k: v for k, v in data["rows"].items() if v["restored"]}
    require(len(rows) == 6, "Expected exactly six calibrated T2 surfaces")
    verified_subset(upstream, work, {**data["files"], ENTRY: ENTRY_SHA})
    transform = json.loads((work / data["transform"]).read_bytes())
    matrix = np.asarray(transform["transformation_matrix"], dtype=float)[:3]
    src, dst = (data["scans"][k]["file"] for k in (AUGUST, DECEMBER))
    require(transform["fit"]["moving_volume"] == dst and transform["fixed_volume"] == src,
            "Unexpected transform")
    stage = work / "august"
    stage.mkdir()
    inputs = {sid: prepare(restored, sid, row, stage) for sid, row in rows.items()}
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, "-B", "-m", "scan_bridge", "carry", "august",
                   "--transform", data["transform"], "--out", str(output.absolute())]
        # Keep the active Python environment, including external dependency directories.
        # The verified copy is first in the new working directory.
        subprocess.run(command, cwd=work, check=True)
    require(not output.is_symlink() and output.is_dir()
            and {p.name for p in output.iterdir()} == {name(s, DECEMBER) for s in rows},
            "Unexpected inventory in the December output")
    results = {s: inspect(output / name(s, DECEMBER), original, matrix, src, dst)
               for s, original in inputs.items()}
    return dict(revision=data["revision"], command_sha256=ENTRY_SHA,
                transform=data["files"][data["transform"]], source=src, target=dst, charts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned scan-bridge checkout")
    parser.add_argument("--restored", type=Path, required=True, help="Parent of the six segment IDs")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--out", type=Path, help="New directory for the six December meshes")
    choice.add_argument("--verify", type=Path, help="Check an earlier output without running the CLI")
    parser.add_argument("--report", type=Path, help="Save the geometry checks outside the meshes")
    args = parser.parse_args()
    folder = args.out or args.verify
    if args.report:
        require(not os.path.lexists(args.report) and not args.report.resolve().is_relative_to(folder.resolve()),
                "Choose a new report filename outside the output tree")
    with tempfile.TemporaryDirectory(prefix="carry-") as work:
        result = run(args.upstream, args.restored, folder, args.verify is not None, Path(work))
    if args.report:
        body = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish(args.report, lambda f: f.write(body))
    counts = result["charts"].values()
    print(len(counts), "surfaces", sum(r["live"] for r in counts), "live knots")
    print("Maximum round-trip error in voxels", max(r["max_roundtrip_voxels"] for r in counts))


if __name__ == "__main__":
    main()
