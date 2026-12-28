"""Compare the same broad area in the archived and calibrated 28-layer T2 stacks.

Use the central pair individually. Neither plane in a 28-layer stack is a center
plane. Sample the source CT independently at each rendered position, and also at
each original sampling position. The inputs are not registered using image data.
"""
import argparse
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np
from scipy import ndimage

from canonical import file_hash
from coarse import checked_run, HERE
from compare import metrics
from oracle import chart_coordinates, linear_ct
from render import cache_file, specification
from restore import sha, write_json
from stackcheck import require

FIELDS = "d293d6275d1c53cfcf250119281a634114670c41c02a675f416a637c61162f94"


def archived(root, site, fetch):
    path = root / site["old_key"]
    for key,pin in {"0/.zarray":site["old_header"],**site["sha256"]}.items():
        if fetch:
            cache_file(path,key,pin,site["old_key"])
        require(file_hash(path/key)==pin, f"Wrong archived chunk {key}")
    header = json.loads((path/"0/.zarray").read_bytes())
    require(header["chunks"]==[28,128,128] and header["shape"]==site["old_shape"]
            and header["compressor"] is None and not header["filters"] and header["dtype"]=="|u1"
            and header["dimension_separator"]=="/" and header["order"]=="C", "Wrong T2 layout")
    start,stop = np.array(site["old_bbox"])
    lo,hi = start//128,(stop+127)//128
    fragment = np.empty((28,*((hi-lo)*128)),np.uint8)
    for r in range(lo[0],hi[0]):
        for c in range(lo[1],hi[1]):
            key = f"0/0/{r}/{c}"
            require(key in site["sha256"], "Incomplete archived crop")
            y,x = (np.array([r,c])-lo)*128
            data = (path/key).read_bytes()
            require(sha(data)==site["sha256"][key], "Changed archive")
            fragment[:,y:y+128,x:x+128] = np.frombuffer(data,np.uint8).reshape((28,128,128))
    sy,sx = start-lo*128
    h,w = stop-start
    return fragment[:,sy:sy+h,sx:sx+w], start


def sample(uv, grid, plane, ct, pins):
    values = np.empty(len(uv),float)
    blocks = set()
    for j in range(0,len(uv),262144):
        part = slice(j,j+262144)
        surface,normal = chart_coordinates(uv[part],grid)
        xyz = surface - (plane-13.5)*normal
        values[part], used = linear_ct(xyz,ct,pins,progress=0)
        blocks.update(used)
    return values, len(blocks)


def compare(args):
    segment,mode,cube,grid = checked_run(args.run)
    require(mode=="coarse28", "Use a 28-layer run (mode coarse28)")
    body = (HERE / "fields.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(body)==FIELDS, "Wrong field table")
    site = json.loads(body)[segment]
    _,recipe,scan,pins,_ = specification(segment,mode)
    for name,pin in recipe["mesh_sha256"].items():
        f = args.run / "restored" / segment / recipe["mesh"] / name
        require(file_hash(f)==pin, "Changed T2 coordinates")
    ct = args.ct if args.cache is None else args.cache/scan
    old,start = archived(args.archive or args.cache,site,args.fetch)
    side = site["size"]
    y,x = site["origin"]
    coords = np.indices((side,side)).reshape(2,-1).T
    uv = (coords+[y,x]+np.array([.5,.5]))/20
    # Match the crop center and phase of the old canvas, not just its extent.
    offset, step = np.asarray(site["old_offset"]), site["old_step"]
    local = uv/step-offset-start
    near = np.rint(local).astype(int)
    require(np.all((near>=16)&(near+16<np.asarray(old.shape[1:]))), "Missing spline context")
    live = old.any(axis=0)
    full = ndimage.minimum_filter(live.astype(np.uint8),size=17,mode="constant")
    common = full[tuple(near.T)].astype(bool)
    between = common & (np.abs(near-local) >= .25).all(1)
    require(common.any() and between.any(), "No shared support")
    anchors = np.unique(near[common],axis=0)
    original_uv = (anchors+start+offset)*step
    report = dict(id=segment,origin_yx=site["origin"],side=side,ct=scan,archive=site["old_key"],
                  old_pitch_um=187.24*step,new_pitch_um=9.362,source=file_hash(__file__),
                  proof=file_hash(args.run/"verified.json"),planes={},files={})
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp)/"views"
        dest.mkdir()
        for plane in (14,13):
            raw,count = sample(np.vstack([uv,original_uv]),grid,plane,ct,pins)
            truth = raw[:len(uv)]
            source = old[plane].astype(float)
            own = source[tuple(anchors.T)]
            current = cube[plane,y:y+side,x:x+side].ravel()
            values = dict(render=current)
            for tag,order in (("nearest",0),("linear",1),("cubic",3),("adjusted",3)):
                im = source + .5*(source>0) if tag=="adjusted" else source
                values[tag] = ndimage.map_coordinates(im,local.T,order=order).clip(0,255)
            summary = dict(ct_blocks=count,old_at_own_sites=metrics(raw[len(uv):],own),
                           full=metrics(truth,current))
            for tag,selection in (("common",common),("between",between)):
                summary[tag] = {k:metrics(truth[selection],v[selection]) for k,v in values.items()}
            report["planes"][plane] = summary
            print(segment,"plane",plane,"shared",int(common.sum()),"cubic MAE",
                  round(summary["common"]["cubic"]["mae"],4),"new MAE",round(summary["common"]["render"]["mae"],4),
                  "own MAE",round(summary["old_at_own_sites"]["mae"],4),flush=True)
            for name,array in dict(cubic=values["cubic"],render=current,raw=truth,shared=common*255).items():
                output = dest / f"{plane}_{name}.png"
                raster = np.rint(array.reshape(side,side)).astype("u1")
                output.write_bytes(imagecodecs.png_encode(raster))
                require(np.array_equal(imagecodecs.png_decode(output.read_bytes()),raster), "PNG readback")
                report["files"][output.name] = file_hash(output)
        write_json(dest/"metrics.json",report)
        require(not args.output.exists(), "Use a fresh output directory")
        dest.rename(args.output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Directory from render.py coarse28")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--ct",type=Path,help="Raw 9.362 µm CT Zarr used for rendering")
    parser.add_argument("--archive",type=Path,help="Old surface-volume mirror containing PHerc0814")
    parser.add_argument("--cache",type=Path,help="Cache used by render.py --fetch")
    parser.add_argument("--fetch",action="store_true",help="Fetch missing archived blocks into the cache")
    args = parser.parse_args()
    if args.cache:
        if args.ct or args.archive:
            parser.error("Use --cache by itself or with --fetch")
    elif not args.ct or not args.archive or args.fetch:
        parser.error("Use --ct and --archive for offline comparison or --cache [--fetch]")
    if args.output.exists():
        parser.error("Use a fresh output directory")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    compare(args)
