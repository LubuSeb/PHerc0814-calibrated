"""Rebuild an arbitrary small window from the original scan, with full-depth checks.

--plan is completely offline. Supply an explicit --fetch to use the public data.
Rows and columns are zero-based in the calibrated chart. The saved NPZ has the
exact requested bounds. Verification uses enclosing 128-pixel tiles, including
the partial tiles at the edge of the chart.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from canonical import VILLA, file_hash
from check_order import pins
from patch_inputs import INDEX, read
from read_stack import MODES, slab
from render import (HEADERS, PITCH, cache_meshes, check_stamps, check_storage,
                    prepare_ct, restore_pair, specification)
from restore import verified_manifest
from stackcheck import check_stack, require, sha
from windows import publish


def bounds(canvas, start, size):
    require(len(start)==len(size)==2 and all(type(x) is int for x in (*start,*size)),
            "Use integer row and column")
    out, span = [], []
    for n, a, length in zip(canvas, start, size, strict=True):
        require(0<=a<a+length<=n,"Requested rectangle leaves the calibrated chart")
        b = a//128*128
        out.append(b)
        span.append(min(n,(a+length+127)//128*128)-b)
    return out, span


def plan(segment, mode, start, size):
    require(mode in MODES and segment in verified_manifest(), "Unknown chart")
    kind,spec,scan,records,signature = specification(segment,mode)
    full,hashes = pins(segment,mode)
    data = read()[segment][mode]
    require(full==[MODES[mode],*spec["canvas"]] and full[1:]==data["shape"]
            and data["manifest"]==signature and len(hashes)==len(data["tiles"]),
            "Wrong scan or source index")
    offset,span = bounds(full[1:],start,size)
    y,x = offset
    h,w = span
    tiles, codes = {}, set()
    for r in range(0,h,128):
        for c in range(0,w,128):
            idx = (y+r)//128*((full[2]+127)//128)+(x+c)//128
            count, *ids = data["tiles"][idx]
            tiles[r,c] = hashes[idx], count
            codes.update(ids)
    files = {k:records[k] for k in HEADERS+[spec["chunks"][i] for i in sorted(codes)]}
    receipt = dict(segment=segment,mode=mode,start_yx=list(start),size_yx=list(size),
                   full_zyx=full,native_start_yx=offset,native_size_yx=span,scan=scan,
                   manifest=signature,chunk_index=INDEX,blocks=len(codes),raw_MiB=2*len(codes),
                   pitch_um=PITCH[kind],mesh=spec["mesh"],tiles=len(tiles),
                   aligned_support=sum(n for _,n in tiles.values()))
    return receipt, files, tiles


class VerifiedCrop:
    """Check all aligned tiles before returning data for the exact request."""
    def __init__(self, receipt, tiles):
        self.info = receipt
        self.todo = dict(tiles)
        self.lo, self.hi = slab(receipt["mode"])
        self.depth = np.zeros((receipt["full_zyx"][0],*receipt["size_yx"]),np.uint8)
        self.origin = [a-b for a,b in zip(receipt["start_yx"],receipt["native_start_yx"])]
        self.forward = 0

    def visit(self, r, c, tile, *_):
        expected, count = self.todo.pop((r,c))
        d,h,w = tile.shape
        full_h,full_w = self.info["native_size_yx"]
        require(tile.dtype==np.uint8 and d==self.depth.shape[0] and
                (h,w)==(min(128,full_h-r),min(128,full_w-c)), "Bad tile dimensions")
        require(sha(tile.tobytes())==expected, f"Wrong full-depth tile at local {r},{c}")
        require(int(tile[self.lo:self.hi].any(axis=0).sum())==count, "Incorrect support")
        if count and sha(tile[::-1].tobytes())!=expected:
            self.forward += 1
        y,x = self.origin
        _,height,width = self.depth.shape
        a,b = max(r,y), min(r+h,y+height)
        u,v = max(c,x), min(c+w,x+width)
        require(b>a and v>u, "Unrelated tile")
        self.depth[:,a-y:b-y,u-x:v-x] = tile[:,a-r:b-r,u-c:v-c]

    def fields(self):
        require(not self.todo,"Incomplete crop")
        p = self.info
        n = len(self.depth)
        return dict(segment=p["segment"],mode=p["mode"],start_yx=np.array(p["start_yx"]),
                    full_zyx=np.array(p["full_zyx"]),nominal_um=p["pitch_um"],
                    offsets_um=(np.arange(n)-(n-1)/2)*p["pitch_um"],
                    input_slice=np.array([self.lo,self.hi]),touched=p["tiles"],
                    depth_zyx=self.depth,support=self.depth[self.lo:self.hi].any(axis=0))


def native(exe, ct, mesh, out, p, crop):
    stack = out/"stack.zarr"
    y,x = p["native_start_yx"]
    h,w = p["native_size_yx"]
    d = p["full_zyx"][0]
    cmd = [exe,"-v",ct,"-s",mesh,"-g",0,"--scale",1,"--cache-gb",1,
           "-n",d,"--slice-step",1,"--voxel-size",p["pitch_um"],"--voxel-unit","micrometer",
           "--pyramid",1,"--strict-scale","--surface-interpolation","linear","--flip-normals",
           "--crop-x",x,"--crop-y",y,"--crop-width",w,"--crop-height",h,
           "--zarr-output",stack]
    with (out/"render.log").open("xb") as log:
        subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,check=True)
    evidence = check_stack(stack,[d,h,w],p["pitch_um"],crop.visit)
    return dict(renderer=file_hash(exe),target=VILLA,log=file_hash(out/"render.log"),**evidence)


def replay(args):
    p, files, tiles = plan(args.segment,args.mode,args.start,args.size)
    print(json.dumps(p,sort_keys=True),flush=True)
    if args.plan:
        return
    require(args.output, "Supply --output for a new result directory")
    require((args.cache is not None and not (args.ct or args.mesh)) or
            (args.ct and args.mesh and not args.cache and not args.fetch),
            "Use --cache [--fetch] or use both --ct and --mesh")
    require(np.prod(args.size)*p["full_zyx"][0] <= 512*1024**2,
            "The requested array exceeds 512 MiB. Use smaller patches or render.py")
    require(args.limit_mib is None or p["raw_MiB"]<=args.limit_mib,
            "Scan block budget exceeded. Reduce the region or increase --limit-mib")
    exe = args.renderer.resolve(strict=True) if args.renderer else None
    if args.cache:
        args.mesh = args.cache
        args.ct = args.cache / p["scan"]
    out = args.output.resolve()
    require(not out.exists() and not args.output.is_symlink(),"Use a fresh output directory")
    for path in (args.mesh.resolve(),args.ct.resolve()):
        require(not out.is_relative_to(path) and not path.is_relative_to(out),
                "Keep output separate from inputs")
    check_storage(out.parent)
    if args.fetch:
        check_storage(args.cache)
        cache_meshes(args.cache,args.segment)
    kind,spec,*_ = specification(args.segment,args.mode)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp)/"restored"
        corrected = restore_pair(args.segment,dest,args.mesh) / spec["mesh"]
        for key,digest in spec["mesh_sha256"].items():
            require(file_hash(corrected/key)==digest, f"Unexpected corrected mesh file {key}")
        seen = {}
        ct = prepare_ct(args,p["scan"],files,seen)
        out.mkdir()
        dest.rename(out/"restored")
    crop = VerifiedCrop(p,tiles)
    if exe:
        mesh = out/"restored"/args.segment/spec["mesh"]
        details = native(exe,ct,mesh,out,p,crop)
    else:
        from patch_numpy import sample
        details = sample(ct,out/"restored",kind,p,files,crop)
    check_stamps(ct,files,seen)
    fields = crop.fields()
    patch = out/"patch.npz"
    publish(patch, lambda f: np.savez_compressed(f,**fields))
    n = int(fields["support"].sum())
    record = dict(plan=p,source=files,engine=details,patch=file_hash(patch),supported=n,
                  script=file_hash(__file__),order_sensitive_tiles=crop.forward)
    publish(out/"receipt.json",lambda f: f.write((json.dumps(record,indent=2)+"\n").encode()))
    print("Verified",p["tiles"],"full-depth tiles.",n,"supported positions in",patch)
    if not crop.forward:
        print("No tile distinguishes depth reversal in this field.")
    if n==0:
        print("No supported positions in the requested rectangle.")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("segment",choices=sorted(verified_manifest()))
    arg.add_argument("mode",choices=sorted(MODES))
    arg.add_argument("--start",type=int,nargs=2,required=True,metavar=("ROW","COL"))
    arg.add_argument("--size",type=int,nargs=2,default=(128,128),metavar=("H","W"))
    arg.add_argument("--plan",action="store_true",help="Report enclosing bounds and transfer size only")
    arg.add_argument("--limit-mib",type=int,help="Upper bound on selected CT block MiB, excluding headers and meshes")
    arg.add_argument("--output",type=Path)
    arg.add_argument("--cache",type=Path,help="Input cache above PHerc0814")
    arg.add_argument("--fetch",action="store_true",help="Download missing public inputs into the cache")
    arg.add_argument("--ct",type=Path,help="Existing raw volume .zarr root")
    arg.add_argument("--mesh",type=Path,help="Original mesh mirror above PHerc0814")
    arg.add_argument("--renderer",type=Path,help="Use vc_render_tifxyz and keep its enclosing six-level stack")
    try:
        replay(arg.parse_args())
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,subprocess.CalledProcessError) as err:
        arg.exit(1,f"Patch stopped: {err}\n")


if __name__=="__main__":
    main()
