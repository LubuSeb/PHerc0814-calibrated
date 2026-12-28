"""Build a file-only vc_reader catalog from a checked installation.

Regenerate the catalog after moving files. Paths are absolute for the host
on which the catalog is built. No legacy or comparison assets are mounted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import handoff
from handoff import relative, require

SAMPLE = "PHerc0814"
MARCH = "20260309142202"
KINDS = {"mesh": "tifxyz-transformed", "stack": "layers-zarr",
         "score": "ink-detection", "preview": "ink-detection-downsampled"}


def project(root, rows, include_stacks):
    """Build from verified rows. Keep original IDs and public origins outside this view."""
    root = root.resolve(strict=True)
    require(root.is_dir(), "Expected an installation folder")
    require(not any(c in root.as_posix() for c in "?#"),
            "Choose a location without # or ? in the path. Villa treats them as URL delimiters.")

    def scan(volume, pitch):
        # Both published CT frames have this orientation. No CT assets are mounted.
        return dict(id=volume, sample_id=SAMPLE, properties=dict(
            pixel_size_um=pitch, z_direction_is_top_to_bottom=True, left_handed_coordinates=False))

    # Villa surfaces() resolves the original volume before visiting transformed meshes.
    volumes, segments = {MARCH: scan(MARCH, 2.399)}, {}
    for row in rows:
        meta, sid = row["sampling"], row["segment"]
        volume, mode = meta["volume"], row["renderer"]
        folder = relative(row["mesh"]["meta.json"]["path"]).parent
        name = folder.parts[2]
        segment = segments.setdefault(sid, dict(
            id=sid, sample_id=SAMPLE, long_id=name, suffix=name[len(sid)+1:],
            original_volume_id=MARCH, data=[],
            properties=dict(original_volume_downscale=1)))
        require(segment["long_id"] == name, "Inconsistent segment folders")
        require(not any(a["parameters"]["target_volume"] == volume for a in segment["data"]),
                "Only one revision is allowed per segment and target in this local view")
        volumes[volume] = scan(volume, meta["pitch_um"])
        paths = dict(mesh=folder.as_posix(), score=row["output"]["score.tif"]["path"],
                     preview=row["preview"]["path"])
        if include_stacks:
            paths["stack"] = row["zarr"]["path"]
        for field, path in paths.items():
            params = dict(target_volume=volume)
            if meta["revision"] is not None:
                params["transform_revision"] = meta["revision"]
            if field in ("score", "preview"):
                params.update(model_id=row["local_recipe"], render_level=0)
            if field == "preview":
                params.update(downscale=8, format="jpg")
            origin = dict(path=path, access_roots=[dict(url=root.as_posix(), type="file")])
            item = dict(type=KINDS[field], origins=[origin], parameters=params,
                        id=f"local-v1-{sid}-{volume}-{mode}-{field}")
            if field == "preview":
                item["creation_info"] = dict(derived_from=dict(source_path=paths["score"]))
            segment["data"].append(item)
    return dict(samples={SAMPLE: dict(sample=dict(id=SAMPLE, properties=dict(type="scroll")),
                                    volumes=volumes, segments=segments)})


def read_uint8(asset, shape):
    """Hash decoded YX bytes through the real native image interface."""
    import numpy as np
    value = hashlib.sha256()
    with asset.source.open(threads=1, max_decode_bytes=512 << 20) as reader:
        require(tuple(reader.shape) == tuple(shape), "Unexpected native image shape")
        for y in range(0, shape[0], 1024):
            h = min(shape[0] - y, 1024)
            pixels = np.asarray(reader[y:y+h, :])
            require(pixels.dtype == np.uint8 and pixels.shape == (h, shape[1]),
                    "Expected one grayscale plane")
            value.update(pixels.tobytes())
    return value.hexdigest()


def probe(scroll, root, row, include_stacks):
    """Check exact selection, dimensions and decoded bytes. No implicit placement."""
    root = root.resolve(strict=True)
    sid, volume = row["segment"], row["sampling"]["volume"]
    group = scroll.segments[sid].on_volume(volume)
    require(len(group.representations) == 2 and len(group.geometry) == 1
            and len(group.surface_volumes) == int(include_stacks), "Unexpected local membership")
    mesh, = group.geometry
    path = root / relative(row["mesh"]["meta.json"]["path"])
    require(Path(mesh.source.storage.location) == path.parent, "Wrong mesh")
    if include_stacks:
        stack, = group.surface_volumes
        require(Path(stack.source.storage.location) == root / relative(row["zarr"]["path"]),
                "Wrong stack")
        with stack.source.open(threads=1, max_decode_bytes=512 << 20) as reader:
            require(list(reader.shape) == row["shape_zyx"], "Unexpected stack size or phase")
    full = row["output"]["score.tif"]
    preview = row["preview"]
    registration = root / relative(row["output"]["registration.json"]["path"])
    pixels = json.loads(registration.read_bytes())["files"]["score.tif"]["pixels"]
    result = dict(segment=sid, volume=volume, renderer=row["renderer"])
    for field, spec, shape, reference in (
            ("score", full, row["shape_zyx"][1:], pixels),
            ("preview", preview, preview["shape_yx"], preview["decoded_uint8_sha256"])):
        asset = group.representations.get(artifact_kind=KINDS[field], model_id=row["local_recipe"])
        require(Path(asset.source.storage.location) == root / relative(spec["path"]),
                f"Wrong {field} selection")
        result[field] = read_uint8(asset, shape)
        require(result[field] == reference, f"Native {field} pixels differ from reference")
    return result


def check(path, root, rows, include_stacks):
    from vc_reader import load
    catalog = load(str(path.resolve(strict=True)), use_cache=False)
    scroll = catalog.samples[SAMPLE]
    for row in rows:
        print(json.dumps(probe(scroll, root, row, include_stacks), sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local handoff installation")
    parser.add_argument("--output", type=Path, required=True, help="New metadata.json outside the installation")
    parser.add_argument("--check-reader", action="store_true", help="Decode both images using vc_reader")
    args = parser.parse_args()
    root = args.folder.resolve(strict=True)
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error("Choose a new file outside the staged tree")
    index = handoff.read_index()
    receipt = handoff.verify(index, root)
    rows = [r for r in index["pairs"] if [r["segment"], r["renderer"]] in receipt["pairs"]]
    stacks = receipt["stacks_included"]
    raw = handoff.encode(project(root, rows, stacks))
    if args.check_reader:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "metadata.json"
            handoff.save(path, raw)
            check(path, root, rows, stacks)
    handoff.save(args.output, raw)
    print(f"Local file paths for {len(rows)} selections. Regenerate after moving or changing hosts.")


if __name__ == "__main__":
    main()
