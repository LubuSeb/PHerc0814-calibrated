"""Restore two co-registered PHerc0814 meshes without changing a vertex.

Only applies to the twelve specific public snapshots in segments.json. Works
offline on an exact local mirror, or downloads those small mesh files on request.
Never replaces the original. Python 3.10+ standard library.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MANIFEST_SHA = "67c471989eafe8b197c81be6597870beb24d842d6218141885cd2803204284c7"
PITCH = {"coarse": 9.362, "fine": 2.399}
GRID_MICRONS = 20 * PITCH["coarse"]
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified_manifest():
    data = Path(__file__).with_name("segments.json").read_bytes().replace(b"\r\n", b"\n")
    if sha(data) != MANIFEST_SHA:
        raise ValueError("Unexpected segment manifest")
    return json.loads(data)


def get_file(mirror, key, expected):
    if mirror is None:
        stream = urlopen(ROOT + key, timeout=60)
    else:
        stream = (mirror / key).open("rb")
    with stream:
        data = stream.read(2_000_001)
    if sha(data) != expected:
        raise ValueError(f"Unexpected bytes for {key}. Check for an upstream update.")
    return data


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def restore_pair(segment, parent, mirror):
    spec = verified_manifest()[segment]
    dest = parent / segment
    if os.path.lexists(dest):
        raise FileExistsError(f"Output already exists: {dest}")
    parent.mkdir(exist_ok=True, parents=True)
    # Both directories and a receipt are prepared before publication.
    with tempfile.TemporaryDirectory(prefix=".pherc0814-", dir=parent) as work:
        staging = Path(work) / segment
        staging.mkdir()
        report = {"segment": segment, "grid_spacing_um": GRID_MICRONS,
                  "grid_rc": spec["grid_rc"], "valid_vertices": spec["valid_vertices"],
                  "source_manifest": MANIFEST_SHA, "meshes": {}}
        for name, voxel_um in PITCH.items():
            entry = spec["meshes"][name]
            key = entry["key"]
            folder = staging / key.rsplit("/", 1)[1]
            folder.mkdir()
            for filename in FILES:
                data = get_file(mirror, key + "/" + filename, entry["sha256"][filename])
                target = folder / filename
                if filename == "meta.json":
                    meta = json.loads(data)
                    old = meta["scale"]
                    scale = [voxel_um / GRID_MICRONS] * 2
                    if meta["format"] != "tifxyz" or len(old) != 2 or not all(
                        math.isclose(a / b, PITCH["coarse"] / PITCH["fine"], rel_tol=1e-6)
                        for a, b in zip(old, scale)
                    ):
                        raise ValueError(f"Scale no longer agrees with the reported discrepancy in {key}")
                    write_json(target, {**meta, "scale": scale})
                    if json.loads(target.read_bytes()) != {**meta, "scale": scale}:
                        raise ValueError(f"Metadata readback failed for {key}")
                else:
                    with target.open("xb") as f:
                        f.write(data)
                    if sha(target.read_bytes()) != entry["sha256"][filename]:
                        raise ValueError(f"Readback failed for {key}/{filename}")
            report["meshes"][name] = {
                "source": ROOT + key + "/", "directory": folder.name,
                "voxel_um": voxel_um, "before": old, "after": scale,
                "sha256": {s: sha((folder / s).read_bytes()) for s in FILES},
            }
        write_json(staging / "receipt.json", report)
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        staging.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", choices=[*verified_manifest(), "all"])
    parser.add_argument("output", type=Path, help="New or existing parent for the corrected pairs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mirror", type=Path, help="Local directory containing PHerc0814/segments")
    source.add_argument("--fetch", action="store_true", help="Fetch only pinned mesh files from the public bucket")
    args = parser.parse_args()
    segments = list(verified_manifest()) if args.segment == "all" else [args.segment]
    try:
        # Fail before any writes if an earlier run already occupies a destination.
        for segment in segments:
            if os.path.lexists(args.output / segment):
                raise FileExistsError(args.output / segment)
        for segment in segments:
            print(restore_pair(segment, args.output, args.mirror))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Restore stopped: {exc}\n")


if __name__ == "__main__":
    main()
