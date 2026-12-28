"""Verify or crop a calibrated PHerc0814 depth package, ZIP64 or extracted.

Without a crop, check every stored file, every level-zero pixel, every mean
pyramid level and the entire score input mask. With --start and --save,
verify the touched level-zero tiles against the kit's own full-depth hashes.
The fast crop does not validate unrelated files or higher pyramid levels.
Use zero-based row and column, then height and width. NPZ input_slice is
half-open. To select the model slab use depth_zyx[lo:hi]. Use a new NPZ
on a local volume with hard-link support. The input archive can be read-only.
"""
import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import tifffile

from check_order import pins
from render import check_pixels, check_render, specification, VILLA
from restore import PITCH, verified_manifest
from stackcheck import check_registration, require, sha, read_tile
from windows import publish

MODES = {"fine":109, "coarse":29, "coarse28":28}
FORMAT = "calibrated PHerc0814 depth 1"
PACKAGES = "49f630bf25c25ab4a0d9dd4c8efcb7aa7442f64eb7fb88c5423cafe78dd08229"


def published_manifest(sid, mode, digests):
    raw = Path(__file__).with_name("depth-archives.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(raw)==PACKAGES, "Unexpected reference list")
    item = json.loads(raw)[f"PHerc0814-{sid}-depth{MODES[mode]}"]
    # Reconstruct the canonical inventory from the entries that will be read.
    contents = "".join(f"{h}  {k}\n" for k,h in sorted(digests.items()))
    require(sid==item["sid"] and mode==item["mode"] and
            sha(contents.encode("ascii"))==item["stamp"],
            "Package differs from this release. Check the original ZIP and kit version.")
    return item


def slab(mode):
    return (23,85) if mode=="fine" else (6,23)


def safe_name(name):
    parts = name.split("/")
    return all(re.fullmatch(r"[a-zA-Z0-9._-]+", s) and s not in (".","..") for s in parts)


@contextmanager
def source(path):
    path = Path(path).resolve(strict=True)
    if path.is_file():
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(names and len(set(names))==len(names) and all(map(safe_name,names)),
                    "Expected the original ZIP with unique members")
            root = names[0].split("/")[0]+"/"
            require(all(k.startswith(root) for k in names), "Unexpected archive layout")
            yield {k[len(root):] for k in names}, lambda name: archive.read(root+name)
    else:
        entries = list(path.rglob("*"))
        require(not any(p.is_symlink() for p in entries), "Expected regular files")
        yield {p.relative_to(path).as_posix() for p in entries if p.is_file()}, \
            lambda name: (path/name).read_bytes()


def identities(names, read):
    require("SHA256SUMS" in names and "verified.json" in names,
            "Open the depth ZIP or the folder containing stack.zarr and verified.json")
    lines = read("SHA256SUMS").decode("ascii").splitlines()
    files = {}
    for line in lines:
        digest,key = line.split("  ",1)
        require(re.fullmatch(r"[a-f0-9]{64}",digest) and safe_name(key)
                and key not in files and key!="SHA256SUMS", "Invalid checksum entry")
        files[key] = digest
    require(names==set(files)|{"SHA256SUMS"}, "Missing or unexpected member")

    def get(key):
        require(key in files, f"Missing {key}")
        body = read(key)
        require(sha(body)==files[key], f"Changed file {key}")
        return body
    return files,get


def describe(files, get):
    info = json.loads(get("provenance.json"))
    sid,mode = info["segment"],info["mode"]
    require(info["format"]==FORMAT and sid in verified_manifest() and mode in MODES,
            "Expected a complete PHerc0814 depth archive")
    item = published_manifest(sid,mode,files)
    require(info["supported"]==item["support"] and info["mesh_step_um"]==187.24,
            "Inconsistent coverage or mesh spacing")
    proof = json.loads(get("verified.json"))
    job = json.loads(get("launch.json"))
    kind,spec,scan,_,pin = specification(sid,mode)
    shape,tile_ids = pins(sid,mode)
    spacing = PITCH[kind]
    require(job["segment"]==proof["id"]==sid and job["mode"]==proof["mode"]==mode and
            job["target_commit"]==VILLA and job["mesh"]==spec["mesh_sha256"] and
            job["scan"]==scan and job["manifest"]==pin and job["portable"] is True and
            proof["launch"]==files["launch.json"] and proof["origin_yx"]==[0,0] and
            proof["example"] is False, "Recipe, surface or scan mismatch")
    require(info["shape_zyx"]==shape==[MODES[mode], *spec["canvas"]]
            and info["nominal_um"]==spacing and info["input_slice"]==list(slab(mode))
            and info["orientation"]=="flipped" and info["interpolation"]=="linear",
            "Wrong sampling convention")
    check_pixels(proof)
    keys = {k[11:]:v for k,v in files.items() if k.startswith("stack.zarr/")}
    require(keys==proof["files"],"Unexpected stack manifest")
    require("zarr.json" not in keys and "0/zarr.json" not in keys and
            {k for k in keys if k.startswith(".")}=={".zattrs",".zgroup"} and
            {k for k in keys if k.startswith("0/.")}=={"0/.zarray"},
            "Unexpected Zarr view")
    require(json.loads(get("stack.zarr/.zgroup"))["zarr_format"]==2, "Wrong group format")
    desc = json.loads(get("stack.zarr/0/.zarray"))
    require(desc["zarr_format"]==2 and desc["shape"]==shape and desc["dtype"]=="|u1"
            and desc["chunks"]==[shape[0],128,128] and desc["order"]=="C"
            and desc["dimension_separator"]=="/" and desc["fill_value"]==0 and
            not desc["filters"] and desc["compressor"]["id"]=="blosc", "Wrong Zarr layout")
    attrs = json.loads(get("stack.zarr/.zattrs"))
    check_registration(attrs,spacing)
    require(attrs["canvas_size"]==shape[:0:-1] and attrs["source_zarr"]==scan.rstrip("/")
            and attrs["slice_step"]==1 and attrs["num_slices"]==shape[0] and
            attrs["source_group"]==0, "Incorrect surface or scan")
    for mode_for_mesh in ("fine","coarse"):
        _,other,*_ = specification(sid,mode_for_mesh)
        for k,h in other["mesh_sha256"].items():
            require(sha(get("restored/"+sid+"/"+other["mesh"]+"/"+k))==h,
                    "Unexpected mesh bytes")
    return sid,mode,proof,spacing,shape,tile_ids


def check(path):
    with source(path) as (names, read):
        files,get = identities(names,read)
        sid,mode,proof,spacing,shape,tile_ids = describe(files,get)
        for key in files:
            if not key.startswith("stack.zarr/"):
                get(key)
        mask = tifffile.imread(io.BytesIO(get("mask.tif")),maxworkers=1)
        require(mask.dtype==np.uint8 and list(mask.shape)==shape[1:], "Invalid mask")
        lo,hi = slab(mode)
        def verify(r,c,tile):
            n = (r//128)*((shape[2]+127)//128) + c//128
            require(sha(tile.tobytes())==tile_ids[n], f"Wrong depth data at {r},{c}")
            selection = mask[r:r+tile.shape[1],c:c+tile.shape[2]]
            require(np.array_equal(selection,np.any(tile[lo:hi],axis=0).astype("u1")*255),
                    f"Support differs near {r},{c}")
        stored = set(proof["files"]), lambda key: read("stack.zarr/"+key)
        result = check_render(None,sid,mode,[0,0],shape,spacing,stored=stored,observe=verify)
        check_pixels(result)
        for key,actual in result.items():
            require(proof[key]==actual, f"Verification mismatch in {key}")
        return dict(segment=sid,mode=mode,shape=shape,files=len(names),
                    supported=int(np.count_nonzero(mask)),decoded=result["level0_sha256"])


def crop(path, start, size):
    """Verify every touched level-zero block, including absent all-zero tiles."""
    with source(path) as (names, read):
        files,get = identities(names,read)
        sid,mode,proof,spacing,shape,expected = describe(files,get)
        d,height,width = shape
        require(len(start)==len(size)==2 and all(type(i) is int for i in (*start,*size)),
                "Use integer row and column")
        y,x = start
        h,w = size
        require(0<=y<y+h<=height and 0<=x<x+w<=width, "Crop outside the registered chart")
        data = np.zeros((d,h,w),np.uint8)
        touched = 0
        for r in range(y//128*128,y+h,128):
            for c in range(x//128*128,x+w,128):
                key = f"stack.zarr/0/0/{r//128}/{c//128}"
                tile = read_tile(get(key),[d,128,128]) if key in files else np.zeros((d,128,128),"u1")
                tile = tile[:,:height-r,:width-c]
                n = r//128*((width+127)//128)+c//128
                require(sha(tile.tobytes())==expected[n], f"Wrong depth data at {r},{c}")
                a,b = max(r,y), min(r+128,y+h)
                e,f = max(c,x), min(c+128,x+w)
                data[:,a-y:b-y,e-x:f-x] = tile[:,a-r:b-r,e-c:f-c]
                touched += 1
        lo,hi = slab(mode)
        return dict(segment=sid,mode=mode,start_yx=np.array(start),full_zyx=np.array(shape),
                    nominal_um=spacing,offsets_um=(np.arange(d)-(d-1)/2)*spacing,
                    input_slice=np.array([lo,hi]),touched=touched,depth_zyx=data,
                    support=data[lo:hi].any(axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    try:
        run(parser)
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Stack read stopped: {exc}\n")


def run(parser):
    parser.add_argument("package",type=Path,help="A stack ZIP or its extracted top-level directory")
    parser.add_argument("--start",type=int,nargs=2,metavar=("ROW","COL"))
    parser.add_argument("--size",type=int,nargs=2,metavar=("H","W"))
    parser.add_argument("--save",type=Path,help="New .npz for a verified full-depth crop")
    a = parser.parse_args()
    if a.start is None and a.save is None and a.size is None:
        print(json.dumps(check(a.package),sort_keys=True))
    elif a.start is None or a.save is None:
        parser.error("Use --start together with --save")
    else:
        root = a.package.resolve(strict=True)
        require(not a.save.exists() and a.save.suffix==".npz" and
                not a.save.resolve().is_relative_to(root), "Use a fresh .npz outside the package")
        fields = crop(root,a.start,a.size or (128,128))
        a.save.parent.mkdir(exist_ok=True,parents=True)
        publish(a.save,lambda stream: np.savez_compressed(stream,**fields))
        print(fields["segment"],fields["mode"],"checked crop",fields["depth_zyx"].shape,
              "tiles",fields["touched"],"supported",int(fields["support"].sum()))


if __name__=="__main__":
    main()
