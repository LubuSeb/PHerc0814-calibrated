"""Import verified PHerc0814 pairs into a new local Villa object store.

The 12 original meta.json files share the string "output_tifxyz". A separate
namespace for each source and repair version prevents UUID collisions. Export
every object again and require exact vertex samples and the intended CT frame.
The database records local paths. Share the recipe instead of the database.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import uuid

import numpy as np
import tifffile

from canonical import file_hash, VILLA
from restore import FILES, GRID_MICRONS, MANIFEST_SHA, PITCH, ROOT, sha, verified_manifest, write_json

VOLUMES = {"coarse": "20250804134230", "fine": "20260309142202"}
META_SHA = "3f281fec7a4c4bd74cce0b1e9cbcb398ca9411b68c60a2342a2ac6edf344cddd"
HERE = Path(__file__).resolve().parent
REPAIR = "pherc0814-grid-187.24um-v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def identify(source_key):
    namespace = uuid.uuid5(uuid.NAMESPACE_URL, ROOT+source_key+"#"+REPAIR)
    return str(namespace), str(uuid.uuid5(namespace, "patch:output_tifxyz"))


def entries(root, segments):
    body = (HERE / "bindings.json").read_bytes().replace(b"\r\n",b"\n")
    check(sha(body)==META_SHA, "Unexpected metadata table")
    hashes = json.loads(body)
    result = []
    for segment, spec in verified_manifest().items():
        if segment not in segments:
            continue
        receipt = json.loads((root/segment/"receipt.json").read_bytes())
        check(receipt["segment"]==segment and receipt["source_manifest"]==MANIFEST_SHA,
              "Restore this pair with restore.py")
        for kind, attrs in spec["meshes"].items():
            key = attrs["key"]
            volume = VOLUMES[kind]
            folder = root/segment/Path(key).name
            check(folder.name.startswith(f"{segment}-on-{volume}-"), "Wrong volume")
            expected = {**attrs["sha256"], "meta.json":hashes[folder.name]}
            check(set(p.name for p in folder.iterdir())==set(FILES) and not folder.is_symlink(),
                  f"Use an unmodified four-file mesh without attached channels: {folder}")
            check({p.name:file_hash(p) for p in folder.iterdir() if p.is_file() and not p.is_symlink()}
                  == expected == receipt["meshes"][kind]["sha256"], f"Changed input {folder}")
            meta = json.loads((folder/"meta.json").read_bytes())
            scale = [PITCH[kind]/GRID_MICRONS]*2
            check(meta["scale"]==scale and meta["uuid"]=="output_tifxyz", f"Unexpected metadata {folder}")
            namespace, identity = identify(key)
            result.append(dict(segment=segment, kind=kind, source=key, namespace=namespace,
                               uuid=identity, coordinates=dict(volume_uuid=volume,scale_factor=1),
                               grid_yx=spec["grid_rc"], valid=spec["valid_vertices"], scale=scale,
                               sha256=expected, channels={}))
    check(len(result)==2*len(segments)==len(set(r["uuid"] for r in result)) and result,
          "Expected exactly two unique surfaces per selected segment")
    return result


def read(path):
    return tifffile.imread(path, maxworkers=1)


def channels(rows, inputs, *, decoded=None):
    """Only unambiguous 20× Reader rasters fit the integer channel layout."""
    from reader import CHECKPOINT, FACTORY, MODEL, REVISION
    from coarse import REFERENCE

    def pinned(name, digest):
        data = (HERE/name).read_bytes().replace(b"\r\n", b"\n")
        check(sha(data)==digest, f"Wrong {name}")
        return json.loads(data)

    reference = pinned("coarse-inputs.json", REFERENCE)
    masks = pinned("reader-support.json", "c6425f3c4bcd25b9e3c4be874985bfb828e06a634642cf1800097d7e6e0f2126")

    coarse = {r["segment"]:r for r in rows if r["kind"]=="coarse"}
    files = {}
    for folder in inputs:
        reg = folder/"registration.json"
        raw = reg.read_bytes()
        value = json.loads(raw)
        check(value.get("mode") in ("coarse28","coarse") and value.get("segment") in coarse,
              "Expected an included surface and a complete Reader output")
        row = coarse[value["segment"]]
        depth = 28 if value["mode"]=="coarse28" else 29
        shape = [20*k for k in row["grid_yx"]]
        expected = reference[row["segment"]][value["mode"]]
        check(value["layers"] == expected["layers"] and expected["shape"] == [depth,*shape]
              and value["model"] == MODEL and value["revision"] == REVISION
              and value["window"] == 384 and value["stride"] == 192
              and value["plane_interval"] == "half-open"
              and value["positive_axis"] == "along the flipped normal"
              and value["zero_based_mesh"] == "(pixel_yx + 0.5) / 20", "Misregistered Reader input")
        check(value["volume"] == VOLUMES["coarse"] and value["checkpoint"]==CHECKPOINT
              and value["source_list"]==FACTORY and value["shape_yx"]==shape
              and value["stack_center_index"]==(depth-1)/2 and value["planes"]==[6,23]
              and value["input_center_offset_um"]==(4.681 if depth==28 else 0)
              and value["input_center_index"]==14 and value["nominal_pitch_um"]==PITCH["coarse"]
              and value["direction"]=="forward on flipped render" and value["villa"]==VILLA,
              f"Check phase and model in {reg}")
        layers = {}
        for role, name, dtype in (("prob","probability_u16.tif","uint16"),("support","mask.tif","uint8")):
            key = f"reader{depth}_{role}"
            check(key not in row["channels"], f"Repeated channel {key}")
            pin = value["files"][name]
            f = folder/name
            check(pin["sha256"] == file_hash(f), f"Changed raster {f}")
            data = read(f)
            check(list(data.shape)==shape and str(data.dtype)==pin["dtype"]==dtype
                  and sha(data.tobytes())==pin["pixels"], f"Bad Reader file {f}")
            row["channels"][key] = dict(pixels=pin["pixels"], dtype=dtype,
                                        shape_yx=shape, registration=sha(raw))
            files[(row["uuid"],key)] = f
            layers[role] = data
        mask = layers["support"]
        check(sha(mask.tobytes())==masks[row["segment"]][value["mode"]],
              f"Wrong registered support {reg}")
        check(np.all((mask==0)|(mask==255)) and np.count_nonzero(mask)==value["support"]>0
              and not layers["prob"][mask==0].any(), f"Bad Reader support {reg}")
        if decoded is not None:
            decoded[row["segment"],depth] = layers
    return files


def invoke(*args):
    run = subprocess.run(list(map(str,args)), capture_output=True, text=True, errors="replace")
    check(run.returncode==0, f"{args[0]} returned {run.returncode}\n{run.stdout}\n{run.stderr}")
    return run.stdout


def require_insert(message):
    # The CLI can exit 0 when an existing object was skipped.
    check(re.findall(r"^(\d+) ingested, (\d+) already in the store, (\d+) problems\s*$",message,re.M)
          == [("1","0","0")], "Did not create exactly one new surface\n"+message)


def verify(folder, exported, row):
    out = json.loads((exported/"meta.json").read_bytes())
    check(out["uuid"]==row["uuid"] and out["coordinates"]==row["coordinates"]
          and out["scale"]==row["scale"] and out["name"]==folder.stem, f"Bad frame or identity {folder}")
    check(out.get("uuid_derivation")==dict(namespace=row["namespace"],name="patch:output_tifxyz"),
          "Wrong UUID derivation")
    expected = set(FILES) | {k+".tif" for k in row["channels"]}
    check({f.name for f in exported.iterdir()}==expected, "Unexpected output files")
    for dim in "xyz":
        key = dim+".tif"
        before, after = read(folder/key), read(exported/key)
        check(list(before.shape)==row["grid_yx"] and before.dtype==after.dtype
              and np.array_equal(before,after), f"XYZ readback failed at {folder}/{key}")
        if dim=="x":
            check(np.count_nonzero(before!=-1)==row["valid"], "Vertex count changed")
    for key, pin in row["channels"].items():
        value = read(exported/(key+".tif"))
        check(list(value.shape)==pin["shape_yx"] and str(value.dtype)==pin["dtype"]
              and sha(value.tobytes())==pin["pixels"], f"Channel mismatch {key}")
    check({s:file_hash(folder/s) for s in FILES}==row["sha256"], "Mesh changed during ingestion")


def checkpoint(path):
    # The final read-only exporter may leave WAL sidecars. Open only the new,
    # private store after all CLI connections have closed. Never remove a WAL.
    check(path.is_file() and not path.is_symlink(), "Missing stage database")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db:
        check(db.execute("PRAGMA application_id").fetchone()==(0x56434F42,)
              and db.execute("PRAGMA user_version").fetchone()==(22,), "Unexpected store version")
        check(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()==(0,0,0),
              "Could not checkpoint the local store")
        check(db.execute("PRAGMA quick_check").fetchall()==[("ok",)], "Database check failed")
    check(all(not os.path.lexists(str(path)+suffix) for suffix in ("-wal","-shm","-journal")),
          "Database is still in use")


def run(args):
    root, dest = args.restored.resolve(strict=True), args.output.absolute()
    check(not os.path.lexists(dest) and not dest.resolve().is_relative_to(root),
          "Choose a new output directory outside the restored meshes")
    check(args.author.strip(), "Supply the local author name for this store")
    segments = list(verified_manifest()) if args.segment=="all" else [args.segment]
    rows = entries(root,segments)
    files = channels(rows,args.reader) if args.reader else {}
    if args.require_both:
        required = {f"reader{d}_{key}" for d in (28,29) for key in ("prob","support")}
        check(all(set(row["channels"])==required for row in rows if row["kind"]=="coarse"),
              "Include both Reader runs for every selected coarse chart")
    ingest = args.ingest.resolve(strict=True)
    export = args.export.resolve(strict=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"checked"
        stage.mkdir()
        store = stage/"PHerc0814.vcobj"
        if files:
            (stage/"registrations").mkdir()
            for row in rows:
                for key, pin in row["channels"].items():
                    label = key.split("_")[0]
                    target = stage/"registrations"/f"{row['uuid']}-{label}.json"
                    source = files[row["uuid"],key].parent/"registration.json"
                    if not target.exists():
                        with target.open("xb") as out:
                            out.write(source.read_bytes())
                    check(file_hash(target)==pin["registration"], "Registration changed")
                    pin["record"] = target.relative_to(stage).as_posix()
        for row in rows:
            folder = root/row["segment"]/Path(row["source"]).name
            opts = [ingest,"--db",store,"--author",args.author,"--no-progress"]
            require_insert(invoke(*opts, "--surface",folder,"--volume-uuid",row["coordinates"]["volume_uuid"],
                                  "--scale-factor",1,"--derive-uuids",row["namespace"]))
            for key in row["channels"]:
                invoke(*opts,"--surface-channel",row["uuid"],key,files[row["uuid"],key])
        # Check all surfaces against the same final state.
        for row in rows:
            folder = root/row["segment"]/Path(row["source"]).name
            target = Path(tmp)/folder.name
            invoke(export,"--db",store,"--uuid",row["uuid"],"--output",target,"--valid-only")
            verify(folder,target,row)
            print(folder.stem,row["uuid"],"verified",len(row["channels"]),"channels",flush=True)
        checkpoint(store)
        write_json(stage/"index.json",dict(version=REPAIR, villa=VILLA, script=file_hash(__file__),
                                          ingest=file_hash(ingest), export=file_hash(export),
                                          store=store.name, sha256=file_hash(store), surfaces=rows))
        check(not os.path.lexists(dest),"Output appeared")
        stage.rename(dest)
    print("Verified",len(rows),"surfaces",dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=[*verified_manifest(),"all"])
    parser.add_argument("--restored",type=Path,required=True,help="Directory from restore.py")
    parser.add_argument("--ingest",type=Path,required=True,help="Path to vc_object_ingest")
    parser.add_argument("--export",type=Path,required=True,help="Path to vc_object_export")
    parser.add_argument("--author",required=True,help="Local edit author for the new store")
    parser.add_argument("--require-both",action="store_true",help="Require both Reader phases on every selected coarse chart")
    parser.add_argument("--reader",type=Path,action="append",default=[],help="Optional reader.py output, repeat per run")
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
