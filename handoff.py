"""Inspect or stage the pinned PHerc0814 repair in an empty local tree.

The default prints the selected inventory. --source verifies archive bytes.
--stage also writes the selected files. --verify checks a moved tree offline.
--pieces reads March depth ZIPs directly from verified release pieces.
No catalog is edited, no upload is performed and no model is downloaded.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile

import piece_zip

HERE = Path(__file__).resolve().parent
VERSION = "PHerc0814-calibrated-v1"
INDEX = "12d7348799a4cb14c8dd1d6077d0df5d8ea53d272705498d1dcd72c8c1652993"
RENDERERS = {
    # historic volume, grid, plane count, step in microns, half-open input, tile, stride, model
    "fine": ("20260309142202", "fine", 109, 2.399, [23, 85], 256, 128,
             "36dd0de84b7b7aa6590184192c7415466cd8a1ba7c1e59f42c6373846373c3e0"),
    "coarse28": ("20250804134230", "coarse", 28, 9.362, [6, 23], 384, 192,
                 "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"),
}
BLOCK = 4 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stream_hash(stream, target=None):
    value = hashlib.sha256()
    while data := stream.read(BLOCK):
        value.update(data)
        if target is not None:
            target.write(data)
    return value.hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return stream_hash(stream)


def relative(name):
    """Only plain relative POSIX names from this inventory and its Zarr members."""
    parts = name.split("/")
    require(all(re.fullmatch(r"[a-zA-Z0-9._-]+", part) and not part.endswith(".")
                for part in parts), f"Invalid relative path {name!r}")
    return PurePosixPath(*parts)


def read_index():
    raw = (HERE / "handoff.json").read_bytes().replace(b"\r\n", b"\n")
    require(digest(raw) == INDEX, "Unexpected handoff inventory")
    index = json.loads(raw)
    require(index["version"] == VERSION, "Different repair version")
    records = index["pairs"]
    tags = {(r["segment"], r["renderer"]) for r in records}
    ids = {sid for sid, _ in tags}
    require(len(records) == 12 and len(ids) == 6 and
            tags == {(s, mode) for s in ids for mode in RENDERERS}, "Expected six pairs")
    check_history(index)
    for record in records:
        check_pair(record)
    return index


def check_history(index):
    """Match both historical IDs and both path revisions to the recorded snapshot."""
    data = (HERE / "catalog-links.json").read_bytes().replace(b"\r\n", b"\n")
    require(digest(data) == "c53f44824618c85c2b015f97176334e142904950081625c93ebf4e0ca5aac301",
            "Different historical catalog reference")
    ref = json.loads(data)
    expected = {(sid, k, v["id"], v["url"]) for sid, row in ref["segments"].items()
                for k, v in row["assets"].items()}
    seen = {(h["segment"], h["key"], h["id"], h["url"]) for h in index["historical"]}
    require(len(index["historical"]) == 68 and expected == seen, "Different archive inventory")
    for row in index["pairs"]:
        sid = row["segment"]
        mode = row["renderer"]
        assets = ref["segments"][sid]["assets"]
        label = "march" if mode == "fine" else "august-t2"
        mesh, stack = assets[label + "_mesh"], assets[label + "_layers"]
        sample = row["sampling"]
        require(mesh["id"] == row["original_mesh"] and stack["id"] == row["original_stack"]
                and stack["url"] == row["historical_url"]
                and all(a["parameters"]["target_volume"] == sample["volume"]
                        and a["parameters"].get("transform_revision") == sample["revision"]
                        for a in (mesh, stack))
                and stack["local"]["renderer"] == mode
                and stack["local"]["plane_count"] == row["shape_zyx"][0]
                and mesh["local"]["meta_sha256"] == row["mesh"]["meta.json"]["sha256"]
                and mesh["url"].endswith("/" + row["mesh"]["meta.json"]["path"][:-9])
                and stack["url"].endswith("/" + row["zarr"]["path"] + "/"),
                f"Different historical stack, metadata or mesh for {sid} {mode}")


def check_pair(row):
    """Use renderer, revision and phase. A grid or CT volume alone is ambiguous."""
    mode = row["renderer"]
    volume, grid, depth, pitch, planes, tile, stride, model = RENDERERS[mode]
    center = (depth - 1) / 2
    slab = (sum(planes) - 1) / 2
    expect = dict(volume=volume, grid=grid, revision="2" if mode == "coarse28" else None,
                  pitch_um=pitch, mesh_at_plane=center, input_slice=planes, input_center=slab,
                  input_offset_um=round((slab - center) * pitch, 6), tile=tile, stride=stride,
                  checkpoint_sha256=model)
    sid = row["segment"]
    require(row["sampling"] == expect and row["shape_zyx"][0] == depth,
            f"{sid} {mode} has different registration or sampling")
    require(row["depth_zip"].endswith(f"/PHerc0814-{sid}-depth{depth}.zip"),
            f"{sid} {mode} has a different depth package")
    stack = relative(row["zarr"]["path"])
    score = relative(row["output"]["score.tif"]["path"])
    preview = relative(row["preview"]["path"])
    require(stack.suffix == ".zarr" and volume in stack.name and
            stack.stem.endswith("-t2") == (mode == "coarse28") and
            score.name == f"PHerc0814-{sid}-{stack.stem}-{row['local_recipe']}-tile{tile}-stride{stride}.tif"
            and preview == score.parent / "downsampled" / (score.stem + "-ds8.jpg")
            and row["preview"]["source_sha256"] == row["output"]["score.tif"]["sha256"],
            f"{sid} {mode} has inconsistent paths or preview")

    maps = row["output"]
    prefix = (f"PHerc0814-{sid}-chart/maps/" if mode == "fine"
              else f"PHerc0814-August/{sid}/reader28/")
    required = {"score.tif", "measured.tif", "mask.tif", "registration.json"}
    required.update({"context.tif", "bend.tif", "center.tif", "probability.tif", "complete.json"}
                    if mode == "fine" else {"probability_u16.tif"})
    require(set(maps) == required, "Different numerical output set")
    for key, entry in maps.items():
        filename = "score.tif" if key == "measured.tif" else key
        require(entry["member"] == prefix + filename, f"Wrong archive member for {sid} {mode} {key}")
        if key != "score.tif":
            require(entry["path"] == f"measurements/{sid}/{mode}/maps/{filename}",
                    "Incorrect measurement path")
    require(maps["measured.tif"]["sha256"] == maps["score.tif"]["sha256"],
            "Different copies of the full size display TIFF")


def check_registration(row, raw):
    """Read the actual model receipt, independently of the archive inventory."""
    outputs = row["output"]
    require(digest(raw) == outputs["registration.json"]["sha256"], "Unexpected registration")
    rec = json.loads(raw)
    kind = row["renderer"]
    sample = row["sampling"]
    expect = {f: e["sha256"] for f, e in outputs.items()
              if f.endswith(".tif") and f != "measured.tif"}
    require(rec["segment"] == row["segment"] and rec["shape_yx"] == row["shape_zyx"][1:]
            and {f: item["sha256"] for f, item in rec["files"].items()} == expect,
            "Registration does not match the selected measurements")
    if kind == "coarse28":
        require((rec["mode"], rec["volume"], rec["checkpoint"], rec["window"], rec["stride"],
                 rec["planes"], rec["support"]) ==
                (kind, sample["volume"], sample["checkpoint_sha256"], sample["tile"], sample["stride"],
                 sample["input_slice"], row["supported"]), "Wrong Reader registration")
    else:
        engine = rec["job"]["engine"]
        require(rec["origin_yx"] == [0, 0] and rec["job"]["shape"] == row["shape_zyx"]
                and rec["counts"]["supported"] == row["supported"] and engine["model"] == sample["checkpoint_sha256"]
                and engine["tile"] == sample["tile"] and engine["stride"] == sample["stride"]
                and engine["steps"] == sample["input_slice"], "Wrong Canonical registration")


def restore_receipts(rows):
    """A receipt describes two restored meshes. Include it once, only for complete pairs."""
    for sid in sorted({r["segment"] for r in rows}):
        pair = [r for r in rows if r["segment"] == sid]
        if len(pair) == 1:
            continue
        require(len(pair) == 2 and {r["renderer"] for r in pair} == set(RENDERERS),
                "Ambiguous restore pair")
        a, b = pair
        item = a["paired_receipt"]
        require(a["mesh_zip"] == b["mesh_zip"] and item == b["paired_receipt"]
                and item["member"] == f"PHerc0814-Start/meshes/{sid}/receipt.json"
                and item["path"] == f"measurements/restored/{sid}/receipt.json",
                "Mismatched paired receipt")
        yield a["mesh_zip"], item


def pick(records, segment=None, renderer=None):
    rows = [r for r in records if (segment is None or r["segment"] == segment)
            and (renderer is None or r["renderer"] == renderer)]
    require(rows, "No calibrated pair matches the selection")
    return rows


def archives(rows, maps_only):
    names = {r[k] for r in rows for k in ("mesh_zip", "maps_zip")}
    if not maps_only:
        names.update(r["depth_zip"] for r in rows)
    return sorted(names)


def locate(base, name):
    key = relative(name)
    found = [p for p in (base / key, base / key.name) if p.is_file()]
    require(len(found) == 1, f"Supply exactly one copy of {name} in the named subfolder or root")
    return found[0]


def verify_archives(base, rows, maps_only, packages, pieces=None):
    found = {}
    march = {r["depth_zip"]:r["segment"] for r in rows if r["renderer"] == "fine"}
    if pieces is not None:
        require(march and not maps_only, "--pieces requires a March stack selection")
    for name in archives(rows, maps_only):
        expected = packages[name]
        if pieces is not None and name in march:
            block = piece_zip.verified(pieces, march[name], expected)
            require(block.name == relative(name).name, "Unexpected March archive")
            print(f"Checked {name} from {len(block.row['parts'])} pieces", flush=True)
            found[name] = block
            continue
        path = locate(base, name)
        require(path.stat().st_size == expected["bytes"] and file_hash(path) == expected["sha256"],
                f"Archive mismatch for {name}")
        print(f"Checked {name}", flush=True)
        found[name] = path
    for row in rows:
        check_pair(row)
        with zipfile.ZipFile(found[row["maps_zip"]]) as src:
            check_registration(row, src.read(row["output"]["registration.json"]["member"]))
        image = row["preview"]
        require(file_hash(HERE / relative(image["source"])) == image["sha256"],
                f"Preview mismatch for {image['source']}")
    return found


def save(target, contents):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(contents)


def copy_checked(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        require(stream_hash(source, stream) == expected, f"Member mismatch for {target.name}")


def zarr_tree(files):
    """Hash of sorted [relative path, length, SHA-256] triples below one Zarr root."""
    return digest(encode(sorted(files)))


def stage_zarr(package, dest, entry):
    prefix = package.stem + "/stack.zarr/"
    root = dest / relative(entry["path"])
    items = []
    with piece_zip.archive(package) as archive:
        for record in archive.infolist():
            if record.filename.startswith(prefix):
                key = record.filename[len(prefix):]
                path = root / relative(key)
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(record) as source, path.open("xb") as target:
                    items.append([key, record.file_size, stream_hash(source, target)])
    require(zarr_tree(items) == entry["tree_sha256"], f"Different CT tree for {package.name}")


def metadata(rows, maps_only):
    return dict(version=VERSION, inventory_sha256=INDEX, stacks_included=not maps_only,
                caution=("Historical stack URLs are for traceability. Never fill a missing stack "
                         "from the old URL. Use only a checked corrected depth archive. "
                         "Use the full-size score with its mask. JPEGs are display only."),
                pairs=[[r["segment"], r["renderer"]] for r in rows],
                assets=[dict(segment=r["segment"], renderer=r["renderer"],
                             volume=r["sampling"]["volume"], sampling=r["sampling"],
                             historical_stack_url=r["historical_url"],
                             historical_stack_id=r["original_stack"],
                             historical_mesh_id=r["original_mesh"],
                             corrected_depth_archive=r["depth_zip"], shape_zyx=r["shape_zyx"],
                             context=r["output"].get("context.tif", {}).get("path"),
                             quantitative=r["output"]["probability.tif" if r["renderer"] == "fine"
                                                      else "probability_u16.tif"]["path"],
                             mesh=r["mesh"]["meta.json"]["path"],
                             stack=None if maps_only else r["zarr"]["path"],
                             score=r["output"]["score.tif"]["path"],
                             mask=r["output"]["mask.tif"]["path"],
                             registration=r["output"]["registration.json"]["path"],
                             preview=r["preview"]["path"]) for r in rows])


def ordinary(row, maps_only):
    yield from row["mesh"].values()
    yield from row["output"].values()
    if not maps_only:
        yield from row["depth_receipts"].values()


def stage(index, rows, maps_only, found, dest):
    """Publish a completion record last. A partial directory can never pass --verify."""
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "NOTICE.md", index["notice"].encode())
    for row in rows:
        print("Writing", row["segment"], row["renderer"], flush=True)
        for group, archive in (("mesh", "mesh_zip"), ("output", "maps_zip"),
                               ("depth_receipts", "depth_zip")):
            if maps_only and archive == "depth_zip":
                continue
            with piece_zip.archive(found[row[archive]]) as src:
                for file in row[group].values():
                    with src.open(file["member"]) as f:
                        copy_checked(f, dest / relative(file["path"]), file["sha256"])
        image = row["preview"]
        with (HERE / relative(image["source"])).open("rb") as f:
            copy_checked(f, dest / relative(image["path"]), image["sha256"])
        if not maps_only:
            stage_zarr(found[row["depth_zip"]], dest, row["zarr"])
    for archive, item in restore_receipts(rows):
        with zipfile.ZipFile(found[archive]) as src, src.open(item["member"]) as f:
            copy_checked(f, dest / relative(item["path"]), item["sha256"])
    save(dest / "receipt.json", encode(metadata(rows, maps_only)))


def tree_files(root):
    for path in root.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), f"Unexpected link at {path}")
        if path.is_file():
            yield path


def verify(index, root, selection=None):
    raw = (root / "receipt.json").read_bytes()
    receipt = json.loads(raw)
    rows = [r for r in index["pairs"] if [r["segment"], r["renderer"]] in receipt["pairs"]]
    require(rows and (selection is None or rows == selection), "Different pair selection")
    maps_only = not receipt["stacks_included"]
    require(raw == encode(metadata(rows, maps_only)), "Different handoff version or receipt")
    require((root / "NOTICE.md").read_bytes() == index["notice"].encode(), "Different notice")
    expected = {root / "NOTICE.md", root / "receipt.json"}
    for _, item in restore_receipts(rows):
        p = root / relative(item["path"])
        require(file_hash(p) == item["sha256"], "Different restore receipt")
        expected.add(p)
    for row in rows:
        check_pair(row)
        check_registration(row, (root / relative(row["output"]["registration.json"]["path"])).read_bytes())
        for e in [*ordinary(row, maps_only), row["preview"]]:
            path = root / relative(e["path"])
            require(path.stat().st_size == e["bytes"] and file_hash(path) == e["sha256"],
                    f"Different file at {path}")
            expected.add(path)
        if not maps_only:
            spec = row["zarr"]
            base = root / relative(spec["path"])
            items = []
            for p in tree_files(base):
                items.append([p.relative_to(base).as_posix(), p.stat().st_size, file_hash(p)])
                expected.add(p)
            require(zarr_tree(items) == spec["tree_sha256"], f"Different CT tree at {base}")
        print("Verified", row["segment"], row["renderer"], flush=True)
    require(expected == set(tree_files(root)), "Missing or unexpected files in staged tree")
    return receipt


def report(index, rows, maps_only):
    for row in rows:
        meta = row["sampling"]
        print(row["segment"], row["renderer"], meta["volume"],
              "x".join(map(str, row["shape_zyx"])), "ZYX", meta["pitch_um"], "um",
              "input center", meta["input_offset_um"], "um from mesh")
    names = archives(rows, maps_only)
    for name in names:
        print(name, index["packages"][name]["bytes"], "bytes")
    inputs = sum(index["packages"][key]["bytes"] for key in names)
    outputs = sum(e["bytes"] for r in rows for e in [*ordinary(r, maps_only), r["preview"]])
    outputs += sum(e["bytes"] for _, e in restore_receipts(rows))
    if not maps_only:
        outputs += sum(r["zarr"]["bytes"] for r in rows)
    print(f"{inputs:,} archive bytes. {outputs:,} payload bytes plus receipts and filesystem overhead.")
    if maps_only:
        print("Mesh and map selection only. No CT stack is staged or checked.")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", help="One 14-digit segment ID. Default is all six.")
    parser.add_argument("--renderer", choices=RENDERERS, help="Defaults to both proposed phases")
    parser.add_argument("--maps-only", action="store_true", help="Omit CT and its receipts")
    parser.add_argument("--source", type=Path, help="Archive root. Verifies all selected inputs.")
    parser.add_argument("--pieces", type=Path, help="Use the March split files in this folder instead of joined ZIPs")
    parser.add_argument("--stage", type=Path, help="New folder. Requires --source.")
    parser.add_argument("--verify", type=Path, help="Check all files in a previously staged folder")
    args = parser.parse_args()
    index = read_index()
    if args.pieces and (not args.source or args.maps_only or args.renderer == "coarse28"):
        parser.error("--pieces requires --source and a March CT selection")
    if args.verify:
        if args.segment or args.renderer or args.maps_only or args.source or args.stage:
            parser.error("Use --verify alone to check the entire staged selection")
        result = verify(index, args.verify)
        print("Includes CT stacks" if result["stacks_included"] else "Maps and meshes only")
        return
    if args.stage:
        if not args.source:
            parser.error("--stage requires --source")
        if args.stage.exists():
            parser.error("Use a new folder for --stage")
    rows = pick(index["pairs"], args.segment, args.renderer)
    size = report(index, rows, args.maps_only)
    if args.source:
        if args.stage:
            parent = next(p for p in args.stage.parents if p.exists())
            require(shutil.disk_usage(parent).free >= size, "Insufficient free space")
        found = verify_archives(args.source, rows, args.maps_only, index["packages"], args.pieces)
        if args.stage:
            stage(index, rows, args.maps_only, found, args.stage)
            verify(index, args.stage, selection=rows)


if __name__ == "__main__":
    main()
