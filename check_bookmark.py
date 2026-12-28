"""Test one or more PHerc0814 bookmarks on a temporary copy of a clean Villa store.

Requires the native vc_object_store binding with linking enabled. Use a fresh
store from to_store.py with the corresponding corrected fine surfaces. Reads
the supplied database only to copy it. Never opens it for editing. A normal
run also exercises native JSON export on Linux.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from canonical import file_hash, VILLA
from coordinates import AUGUST, MARCH, grid_at
from find_point import locate, registration, reference
import review_pin
from restore import verified_manifest
from to_store import identify, REPAIR
from windows import publish, require

FRAME = {"volume_uuid":MARCH, "scale_factor":1}


def validate(pin, restored, info):
    """Check frame, exact input anchor, source digest and intended object UUID."""
    doc = review_pin.read(pin)
    item = doc["collections"]["1"]
    tags = item["tags"]
    sid = tags["segment"]
    row = locate(sid,tags["grid"],[int(tags["row"]),int(tags["column"])],estimate=False)
    grid = grid_at(restored,sid,"fine")
    want = review_pin.document(row,grid)
    require(doc==want, "Bookmark differs from the original grid, frame or XYZ")
    mesh = verified_manifest()[sid]["meshes"]["fine"]["key"]
    matches = [r for r in info["surfaces"] if r["segment"]==sid and r["kind"]=="fine"]
    require(len(matches)==1,"Expected one matching fine surface in the store")
    surface = matches[0]
    namespace,target = identify(mesh)
    require(surface["source"]==mesh and surface["coordinates"]==FRAME and
            surface["uuid"]==target and surface["namespace"]==namespace,
            "Incorrect calibrated surface identity")
    return item, target, row


def verify_link(db, uid, target, xyz):
    edge, = db.edges_of(uid)
    require({edge["a"],edge["b"]}=={target,uid} and edge["kind"]=="point-surface"
            and edge["meta"]["coordinate_frame"]["volume_uuid"]==MARCH,
            "Incorrect surface or scan")
    anchor = edge["a_anchor" if edge["a"]==uid else "b_anchor"]
    require(list(anchor["position"])==xyz and
            anchor["points"]==[dict(array="point_ids",index=[1])],
            "Point identity changed on import")
    hit = edge["meta"]["point_collection_surface"]
    require(0<=hit["distance"]<=2.5 and len(hit["ij"])==2 and
            all(math.isfinite(v) for v in hit["ij"]),"Invalid projected point")
    return hit


def verify_read(db, item):
    uid = item["uuid"]
    single, = db.point_collections([uid],MARCH)
    require(single["uuid"]==uid and single["ids"]==[1] and single["name"]==item["name"]
            and single["points"]==[item["points"]["1"]["p"]], "Point changed on read")


def trial(db, pin, item, target, row, dest, restored):
    uid = item["uuid"]
    xyz = item["points"]["1"]["p"]
    # Supply a conflicting context first. Nothing should be ingested.
    bad = db.ingest_geometry_source("point_collection",str(pin),
            coordinate_context=dict(volume_uuid=AUGUST,scale_factor=1))
    require(bad["ingested"]==0 and "conflict" in " ".join(bad["problems"]).lower(),
            "Conflicting scanner frame did not fail as expected")
    result = db.ingest_geometry_source("point_collection",str(pin),coordinate_context=FRAME)
    require(result["ingested"]==1 and result["uuids"]==[uid] and not result["problems"],
            "Expected one new collection in the temporary copy")
    verify_read(db,item)
    # Restrict BOTH endpoints. Overlapping meshes may share scanner positions.
    limits = dict(volume_uuid=MARCH,collection_uuids=[uid],surface_uuids=[target])
    a = db.link_point_collections_to_surfaces(**limits)
    require(a["edges_created"] in (0,1) and not a["problems"] and not a["stale_removed"],
            "Unexpected native link result")
    linked = a["edges_created"]==1
    if linked:
        hit = verify_link(db,uid,target,xyz)
    else:
        require(not db.edges_of(uid),"Unexpected point relation")
        hit = {"ij":None, "distance":None}
    repeat = db.link_point_collections_to_surfaces(**limits)
    require(repeat["edges_skipped_existing"]==int(linked) and not repeat["edges_created"] and
            not repeat["problems"] and not repeat["stale_removed"], "Repeat changed links")
    if dest is not None:
        db.export_geometry(uid,str(dest))
        doc = review_pin.read(dest)
        recovered = review_pin.recover(doc,restored,estimate=False)
        require(recovered.pop("verified_point")["uuid"]==uid and recovered==row,
                "The exported bookmark lost its address")
        out = doc["collections"]["1"]
        require(doc["vc_pointcollections_json_version"]=="1" and out["uuid"]==uid and
                out["name"]==item["name"] and out["coordinates"]==FRAME and
                out["points"]["1"]["p"]==xyz, "Native export changed the point")
    address = review_pin.knots(row)
    same_cell = pixel = error = None
    if linked:
        ij = np.array(hit["ij"],float)
        same_cell = np.floor(ij).tolist()==np.floor(address).tolist()
        error = float(np.linalg.norm(ij-address))
        if row["input_grid"]=="archive":
            pixel = np.floor(ij*20).astype(int).tolist()
        else:
            reg = registration(row["segment"],reference(row["segment"])["shape"])
            pixel = np.floor(ij/reg["step"]-reg["offset_yx"]+.5).astype(int).tolist()
    result = dict(name=item["name"],point_collection=uid,source_sha256=file_hash(pin),
                  surface=target,xyz=xyz,volume=MARCH,segment=row["segment"],
                  grid=row["input_grid"],yx=row["input_yx"],knot_yx=address.tolist(),
                  projected_knot_yx=hit["ij"],distance_voxels=hit["distance"],
                  knot_error=error,projection_within_input_cell=same_cell,linked=linked,
                  projected_yx=pixel,same_pixel=(pixel==row["input_yx"] if linked else None),
                  conflicting_context_rejected=True,unchanged_on_repeat=True,
                  recovered_exact_address=True if dest is not None else None,
                  native_export=dest is not None)
    print(result["name"],"distance",result["distance_voxels"],
          "voxels, grid difference",result["knot_error"],"knots",flush=True)
    return result


def confirm(store, restored, pins, export=True):
    from vc_object_store import ObjectStore
    info = json.loads((store/"index.json").read_bytes())
    require(info["store"]=="PHerc0814.vcobj" and info["villa"]==VILLA and
            info["version"]==REPAIR,"Unsupported store")
    cases = [(p,*validate(p,restored,info)) for p in pins]
    require(cases and len(cases)==len({item["uuid"] for p,item,t,row in cases}),
            "Use distinct bookmarks")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"review.vcobj"
        source = store/info["store"]
        shutil.copyfile(source,path)
        require(file_hash(path)==info["sha256"],"Expected the original closed store")
        with ObjectStore.open(str(path),read_only=False,author="local-replay") as db:
            report = [trial(db,p,item,t,row,Path(d)/(item["uuid"]+".json") if export else None,restored)
                      for p,item,t,row in cases]
        with ObjectStore.open(str(path),read_only=True) as db:
            for (p,item,target,row),entry in zip(cases,report,strict=True):
                verify_read(db,item)
                if entry["linked"]:
                    verify_link(db,item["uuid"],target,item["points"]["1"]["p"])
                else:
                    require(not db.edges_of(item["uuid"]),"Unexpected edge on reopen")
    return dict(villa=VILLA,closed_source_sha256=info["sha256"],bookmarks=report,
                read_only_reopen=True,geometry="Bilinear input, triangulated projection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store",type=Path,help="Complete folder produced by to_store.py")
    parser.add_argument("restored",type=Path,help="Corrected mesh root")
    parser.add_argument("pins",type=Path,nargs="+",help="Bookmarks made by find_point.py")
    parser.add_argument("--no-export",action="store_true",help="Skip filesystem-dependent export")
    parser.add_argument("--output",type=Path,help="New JSON report")
    parser.add_argument("--require-link",action="store_true",
                        help="Also require each projection to return to its input pixel")
    args = parser.parse_args()
    record = confirm(args.store,args.restored,args.pins,not args.no_export)
    if args.output:
        raw = (json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        publish(args.output,lambda f:f.write(raw))
    cases = record["bookmarks"]
    linked = sum(q["linked"] for q in cases)
    same = sum(bool(q["same_pixel"]) for q in cases)
    print("Verified",len(cases),"point imports and reads.",linked,"native links.",
          same,"return to the same pixel.")
    if args.require_link:
        require(same==len(cases),"A native link is missing or projects to a different pixel")


if __name__=="__main__":
    main()
