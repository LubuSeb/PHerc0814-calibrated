"""Make one calibrated slice straight from the public scan with NumPy.

No compiled Villa checkout, GPU, weights or model required. This is a separate
trilinear reconstruction. The full-volume renderer remains the production path.
Use --fetch once to populate the cache. Omit it for an entirely offline replay.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np
from scipy import ndimage
import tifffile

from canonical import file_hash
from compare import archive, metrics
from crosscut import crossing, needed, sample
from fields import archived, FIELDS
from oracle import chart_coordinates, linear_ct
from render import cache_file, specification
from restore import sha, restore_pair, verified_manifest, write_json
from section import section
from stackcheck import require
from windows import HERE, MASKS, Plan

EXTRA = "d193e9e005a8fb37d7a9b2308dd30cbfbe861267affc1b0c79e3cda0d62fd828"


def pinned(name, code):
    data = (HERE/name).read_bytes().replace(b"\r\n",b"\n")
    require(sha(data)==code, f"Changed input {name}")
    return json.loads(data)


def raw_keys(xyz):
    """Cover both ends of each trilinear interval. At most eight blocks per sample."""
    require(np.isfinite(xyz).all() and (xyz>=0).all(), "Invalid coordinates")
    lo = np.floor(xyz[:,::-1]).astype(np.int32)
    keys = set()
    for a in range(0,len(lo),131072):
        same = lo[a:a+131072]
        start,end = same//128,(same+1)//128
        # The scan has fewer than 1,000 blocks along each axis.
        require((end<1000).all(), "Outside the specified scan")
        boundary = (end!=start).any(axis=1)
        packed = start @ np.array([1000000,1000,1])
        keys.update(np.unique(packed).tolist())
        if boundary.any():
            for dy in (0,1):
                for dx in (0,1):
                    for dz in (0,1):
                        ix = (same[boundary]+[dz,dy,dx])//128
                        keys.update(np.unique(ix @ np.array([1000000,1000,1])).tolist())
    return {f"0/{k//1000000}/{k//1000%1000}/{k%1000}" for k in keys}


def bring(root, prefix, pins, fetch):
    def one(name):
        if fetch:
            cache_file(root/prefix,name,pins[name],prefix)
        else:
            require(file_hash(root/prefix/name)==pins[name], f"Wrong local data {name}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(one,sorted(pins)):
            pass


def png(path, image):
    image = np.rint(image).clip(0,255).astype(np.uint8)
    path.write_bytes(imagecodecs.png_encode(image))
    require(np.array_equal(imagecodecs.png_decode(path.read_bytes()),image), "PNG readback")


def surface(uv, grid, offset):
    point,unit = chart_coordinates(uv,grid)
    return point if offset==0 else point - offset*unit


def run(segment, fine, cache, fetch, dest):
    mode = "example" if fine else "coarse28"
    kind,recipe,scan,pins,_ = specification(segment,mode)
    for entry in verified_manifest()[segment]["meshes"].values():
        bring(cache,entry["key"]+"/",entry["sha256"],fetch)
    mesh = restore_pair(segment,dest/"restored",cache) / recipe["mesh"]
    for k,v in recipe["mesh_sha256"].items():
        require(file_hash(mesh/k)==v, "Mesh recipe mismatch")
    grid = np.stack([tifffile.imread(mesh/(k+".tif"),maxworkers=1) for k in "xyz"],-1)
    if fine:
        plan = Plan(segment,True)
        side,plane,delta,pitch = 384,54,0.,2.399
        origin = plan.base
        phase = origin+plan.offset
        step = float(np.float32(2.399/187.24))
        old_step,old_offset = 1/20,.5
        old,active,lo,previous = archive(segment,cache,fetch)
    else:
        site = pinned("fields.json",FIELDS)[segment]
        side,plane,delta,pitch = site["size"],14,.5,9.362
        origin = np.asarray(site["origin"])
        phase,step = origin+.5,1/20
        old_step,old_offset = site["old_step"],np.array(site["old_offset"])
        cube,lo = archived(cache,site,fetch)
        old,active,previous = cube[plane],cube.any(0),site["old_key"]
    points = np.indices((side,side)).reshape(2,-1).T
    uv = (points+phase)*step
    local = uv/old_step-old_offset-lo
    nearest = np.rint(local).astype(int)
    require(np.all((nearest>=16)&(nearest+16<np.asarray(old.shape))), "Missing halo")
    safe = ndimage.minimum_filter(active.astype("u1"),size=17,mode="constant")
    keep = safe[tuple(nearest.T)].astype(bool)
    require(keep.any(), "No shared support")
    xyz = np.empty((len(uv),3))
    for j in range(0,len(uv),131072):
        part = slice(j,j+131072)
        xyz[part] = surface(uv[part],grid,delta)
    required = raw_keys(xyz)
    if fine:
        center = surface((np.array([[191.5,191.5]])+phase)*step,grid,0)[0]
        cx,cy,z = np.rint(center).astype(int)
        yy,xx = np.indices((224,224)).reshape(2,-1)
        required |= raw_keys(np.column_stack([xx+cx-112,yy+cy-112,np.full(xx.shape,z)]))
    else:
        trace = crossing(grid,origin,side,512,plane)
        pins = {**pins,**pinned("extra-xy.json",EXTRA)[segment]}
        required |= needed(trace)
    print(f"{segment}  {side} x {side}  {pitch} um pitch  plane {plane}",flush=True)
    print(f"Verifying {len(required)} raw blocks ({2*len(required)} MiB)",flush=True)
    bring(cache,scan,{k:pins[k] for k in required|{"0/.zarray"}},fetch)
    fresh,used = linear_ct(xyz,cache/scan,pins,progress=0)
    if fine:
        section(dest,grid,phase,step,cache/scan,pins)
    else:
        png(dest/"xy.png",sample(trace,cache/scan,pins))
        trace.update(blocks=sorted(needed(trace)),ct_sha256=file_hash(dest/"xy.png"))
        write_json(dest/"xy.json",trace)
    # The fine comparison grants the archive half a level for quantization bias.
    levels = old.astype(float)+(.5 if fine else 0)*(old>0)
    cubic = ndimage.map_coordinates(levels,local.T,order=3).clip(0,255)
    between = keep & (np.abs(local-nearest)>=.25).all(1)
    fields = {"archive":cubic,"direct":fresh,"common":255*keep,"between":255*between}
    for name,value in fields.items():
        png(dest/(name+".png"),value.reshape(side,side))
    report = dict(segment=segment,mode=mode,resolution=kind,origin_yx=origin.tolist(),side=side,pitch_um=pitch,
                  depth=109 if fine else 28,positive_axis="along the flipped normal",
                  archive=previous,archive_pitch_um=187.24*old_step,plane=plane,
                  center_offset_voxels=delta,center_offset_um=delta*pitch,ct=scan,chunks=len(required),image_chunks=len(used),
                  raw_sha256={k:pins[k] for k in sorted(required)},
                  archive_cubic_vs_ct=metrics(fresh[keep],cubic[keep]),
                  archive_cubic_between_centers=metrics(fresh[between],cubic[between]),
                  script=file_hash(__file__),sampler=file_hash(HERE/"oracle.py"),
                  files={f.name:file_hash(f) for f in sorted(dest.iterdir()) if f.is_file()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("--fine",action="store_true",help="Use one of the two 384-pixel 2.399 µm examples")
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true",help="Fetch missing inputs rather than working offline")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.fine and args.segment not in MASKS:
        parser.error("Use --fine with "+" or ".join(MASKS))
    path,cache = args.output.resolve(),args.cache.resolve()
    require(not path.exists() and not path.is_relative_to(cache) and not cache.is_relative_to(path),
            "Use a fresh output outside the cache")
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        dest = Path(temp)/"preview"
        dest.mkdir()
        report = run(args.segment,args.fine,cache,args.fetch,dest)
        write_json(dest/"metrics.json",report)
        require(not path.exists(),"Use a fresh output")
        dest.rename(path)
    print("Cubic reconstruction vs directly sampled scan",report["archive_cubic_vs_ct"])
    print("See",path/"archive.png","and",path/"direct.png")


if __name__=="__main__":
    main()
