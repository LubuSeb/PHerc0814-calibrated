"""Measure a 384 x 384 example against raw scan samples, without a model.

For each stack use the physical center plane (54 of 109). Read the exact XYZ
images held fixed in this correction. Compare against the archived stack
on its own sample centers before judging reconstruction between centers.
"""
import argparse
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np
from scipy import ndimage
import tifffile

from canonical import file_hash
from oracle import chart_coordinates, linear_ct
from render import cache_file, specification
from restore import sha, write_json
from stackcheck import require
from section import section
from windows import HERE, Plan, Source

EXAMPLES = "46d3227a4016c1eecfa6018c685c7e64089ef92deaf53bd14cb90b1ac434f87b"


def archive(segment, root, fetch):
    data = (HERE / "examples.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(data)==EXAMPLES, "Wrong archived inputs list")
    spec = json.loads(data)[segment]
    path = root / spec["relative"]
    names = []
    for key, code in spec["sha256"].items():
        if fetch:
            cache_file(path,key,code,spec["relative"])
        require(file_hash(path/key)==code, f"Unexpected archived file {key}")
        if key.startswith("0/0/"):
            _,_,y,x = key.split("/")
            names.append((int(y),int(x),key))
    header = json.loads((path/"0"/".zarray").read_bytes())
    require(header==spec["headers"] and header["chunks"]==[109,128,128]
            and header["compressor"] is None and not header["filters"]
            and header["dtype"]=="|u1" and header["order"]=="C", "Unexpected archived encoding")
    blocks = np.array([a[:2] for a in names],int)
    lo = blocks.min(axis=0)*128
    h,w = blocks.max(axis=0)*128+128-lo
    require(len(names)*128**2==h*w, "Incomplete comparison patch")
    center = np.empty((h,w),np.uint8)
    live = np.empty((h,w),bool)
    for r,c,key in names:
        y,x = np.array([r,c])*128-lo
        raw = np.frombuffer((path/key).read_bytes(),np.uint8).reshape((109,128,128))
        center[y:y+128,x:x+128] = raw[54]
        live[y:y+128,x:x+128] = np.any(raw,axis=0)
    return center,live,lo,spec["relative"]


def metrics(truth, sampled):
    error = np.abs(truth.astype(float)-sampled.astype(float))
    require(error.size and np.isfinite(error).all(),"Encountered non-finite CT")
    return dict(n=int(error.size),mae=float(error.mean()),rmse=float(np.sqrt((error**2).mean())),
                max_error=float(error.max()),within_one=int(np.sum(error<=1)))


def compare(args):
    record = json.loads((args.run/"verified.json").read_bytes())
    require(record.get("example") is True,"Select one of the two 384-pixel examples")
    segment = record["id"]
    plan = Plan(segment,True)
    _,spec,scan,pins,_ = specification(segment,"example")
    site = args.run / "restored" / segment / spec["mesh"]
    for key,code in spec["mesh_sha256"].items():
        require(file_hash(site/key)==code,f"Mesh changed: {key}")
    grid = np.stack([tifffile.imread(site/(k+".tif"),maxworkers=1) for k in "xyz"],axis=-1)
    source = Source(plan,args.run/"stack.zarr",args.run/"verified.json")
    source.check_reference()
    fresh = np.empty((384,384),np.uint8)
    for y in range(0,384,128):
        for x in range(0,384,128):
            fresh[y:y+128,x:x+128] = source.block(*(plan.base+[y,x]))[54-23]

    ct = args.ct if args.cache is None else args.cache/scan
    old,live,first,source_key = archive(segment,args.archive or args.cache,args.fetch)
    # The archived grid has 20 pixels per interval. Both have depth step 2.399 um.
    pitch = float(np.float32(2.399/187.24))
    positions = np.indices(fresh.shape).reshape(2,-1).T
    uv = (positions+plan.base+plan.offset)*pitch
    old_rc = uv*20-.5
    local = old_rc-first
    neighbor = np.rint(local).astype(int)
    require(np.all((neighbor>=16) & (neighbor+16<old.shape)),"Missing spline halo")
    support = ndimage.minimum_filter(live.astype(np.uint8),size=17,mode="constant")
    keep = support[tuple(neighbor.T)].astype(bool)
    require(keep.any(),"No common comparison region")
    near = np.unique(neighbor[keep],axis=0)
    physical = chart_coordinates(uv,grid)[0]
    prior = chart_coordinates((near+first+.5)/20,grid)[0]
    direct,keys = linear_ct(np.concatenate((physical,prior)),ct,pins,progress=0)
    truth,original = direct[:len(uv)],direct[len(uv):]
    # The archive was quantized near the lower integer. Give the interpolation
    # controls the favorable half-level adjustment on nonzero center samples.
    levels = old.astype(float)+.5*(old>0)
    images = {"nearest":ndimage.map_coordinates(levels,local.T,order=0),
              "linear":ndimage.map_coordinates(levels,local.T,order=1),
              "cubic":ndimage.map_coordinates(levels,local.T,order=3),
              "render":fresh.ravel()}
    images = {k:np.clip(v,0,255) for k,v in images.items()}
    far = keep & np.all(np.abs(local-neighbor)>=.25,axis=1)
    summary = dict(segment=segment,origin_yx=plan.base.tolist(),pixels=len(uv),usable=int(keep.sum()),
                   plane=54,ct=scan,archived=source_key,ct_blocks_used=len(keys),
                   archived_at_own_centers=metrics(original,old[tuple(near.T)]),
                   raw_at_every_center=metrics(truth,fresh.ravel()),
                   common={k:metrics(truth[keep],a[keep]) for k,a in images.items()},
                   between={k:metrics(truth[far],a[far]) for k,a in images.items()},
                   script=file_hash(__file__),section=file_hash(HERE/"section.py"),sampler=file_hash(HERE/"oracle.py"),
                   proof=file_hash(args.run/"verified.json"),examples=EXAMPLES)
    print(segment,"ordered source CT comparison, 8-bit levels")
    print("Old at own centers",summary["archived_at_own_centers"])
    for name in ("common","between"):
        for method,value in summary[name].items():
            print(f"{name:10} {method:9} n={value['n']:6}   MAE={value['mae']:.4f}")
    # Output intensity PNGs use the identical linear [0,255] LUT. Direct CT
    # and the renderer can look identical after rounding. Keep full precision.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp)/"comparison"
        dest.mkdir()
        images.update(direct=truth,common=keep.astype("u1")*255,between=far.astype("u1")*255)
        files = {}
        for name,values in images.items():
            path = dest/(name+".png")
            image = np.rint(values.reshape(384,384)).astype("u1")
            path.write_bytes(imagecodecs.png_encode(image))
            require(np.array_equal(imagecodecs.png_decode(path.read_bytes()),image), "PNG readback")
            files[path.name] = file_hash(path)
        section(dest,grid,plan.base+plan.offset,pitch,ct,pins)
        for name in ("xy.json","xy.png"):
            files[name] = file_hash(dest/name)
        fields = dest/"levels.npz"
        np.savez_compressed(fields,**{k:v.reshape(384,384) for k,v in images.items()})
        files[fields.name] = file_hash(fields)
        write_json(dest/"metrics.json",dict(summary,files=files))
        require(not args.output.exists(),"Use a new output directory")
        dest.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Example render directory")
    parser.add_argument("--output",required=True,type=Path,help="New comparison directory")
    parser.add_argument("--ct",type=Path,help="Original 2.399 um CT Zarr used for rendering")
    parser.add_argument("--archive",type=Path,help="Old surface-volume mirror containing PHerc0814")
    parser.add_argument("--cache",type=Path,help="Reuse the cache from render.py --fetch")
    parser.add_argument("--fetch",action="store_true",help="Fetch missing archived blocks into the cache")
    args = parser.parse_args()
    if args.cache is not None:
        if args.ct or args.archive:
            parser.error("Use --cache by itself or with --fetch")
    elif not args.ct or not args.archive or args.fetch:
        parser.error("Use --ct and --archive for offline comparison or --cache [--fetch]")
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    compare(args)


if __name__=="__main__":
    main()
