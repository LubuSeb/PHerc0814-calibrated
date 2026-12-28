"""Repeat a signed fine-detail comparison on two acquisitions of PHerc0814.

Usage: python detail.py 20260225160055-h1 --cache inputs --output replay --fetch
Add --renderer /path/to/vc_render_tifxyz to include the native 1-plane render.
Use 'all' for the 15 preselected sites. Without --fetch the cache is read-only.
The zero-shift and aligned results always appear together. Neither measures ink.
"""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import fft, ndimage
import tifffile

from canonical import file_hash
from oracle import chart_coordinates, linear_ct
from preview import bring
from restore import GRID_MICRONS, PITCH, restore_pair, sha, verified_manifest, write_json
from stackcheck import check_stack, require

PIN = "ecd85b2eebe8790dc5da05fd3863fa6f0c62fc27e30d428d64f6c67f7f93e9cf"
STEP = float(np.float32(PITCH["fine"]/GRID_MICRONS))
BORDER = ([(y,x) for y in (8,568) for x in range(96,481,64)] +
          [(y,x) for x in (8,568) for y in range(96,481,64)])
CENTER = list(product(range(128,449,64),repeat=2))
TAPER = np.outer(np.hanning(64),np.hanning(64))
FY,FX = np.meshgrid(np.fft.fftfreq(64),np.fft.fftfreq(64),indexing="ij")
R = np.hypot(FY,FX)
LOW = (R>=2/64) & (R<=.10)
HIGH = (np.maximum(abs(FY),abs(FX))>=12/64) & (R<=.29)


def coefficients(a, blocks, band, shift=(0,0)):
    y,x = shift
    view = np.stack([a[r+y:r+y+64,c+x:c+x+64] for r,c in blocks]).astype(float)
    require(view.shape==(len(blocks),64,64),"Truncated region")
    f = fft.fft2((view-view.mean((1,2),keepdims=True))*TAPER,norm="ortho",workers=1)
    return f[:,band].ravel()


def cosine(a,b):
    # Signed real inner product including the imaginary components.
    bottom = np.sum(abs(a)**2)*np.sum(abs(b)**2)
    require(np.isfinite(bottom) and bottom>0,"Undefined comparison")
    return float(np.sum((a.conj()*b).real)/np.sqrt(bottom))


def fit(old, target):
    """Use only the old cubic enlargement and the other scan's perimeter."""
    a = coefficients(old,BORDER,LOW)
    values = {s:cosine(a,coefficients(target,BORDER,LOW,s))
              for s in product(range(-4,5),repeat=2)}
    return min(values,key=lambda s:(-values[s],s[0]**2+s[1]**2,s))


def score(data, target, shift):
    b = coefficients(target,CENTER,HIGH,shift)
    return {k:cosine(coefficients(v,CENTER,HIGH),b) for k,v in data.items()}


def grid(directory):
    return np.stack([tifffile.imread(directory/(k+".tif"),maxworkers=1) for k in "xyz"],-1)


def archive(root, pins, start, stop):
    """Read only the necessary published 109-plane chunks, with interpolation halo."""
    z = json.loads((root/"0/.zarray").read_bytes())
    require(z["chunks"]==[109,128,128] and z["dtype"]=="|u1" and z["order"]=="C"
            and not z["compressor"] and not z["filters"],"Unexpected archive")
    image = np.zeros(stop-start,np.uint8)
    valid = np.zeros_like(image,bool)
    for k in pins:
        if k=="0/.zarray":
            continue
        chunk = np.frombuffer((root/k).read_bytes(),"u1").reshape(109,128,128)
        loc = np.asarray(k.split("/")[-2:],int)*128
        lo,hi = np.maximum(loc,start),np.minimum(loc+128,stop)
        src = tuple(slice(a,b) for a,b in zip(lo-loc,hi-loc))
        dst = tuple(slice(a,b) for a,b in zip(lo-start,hi-start))
        image[dst] = chunk[54][src]
        valid[dst] = chunk.any(0)[src]
    require(valid.all(),"Missing archive pixels")
    return image.astype(float)+.5  # allow for historical truncation


class LevelOne:
    """Expose exactly one 2.258 µm level to the zero-based raw sampler."""
    def __init__(self, path):
        self.path = path

    def __truediv__(self,key):
        require(key.startswith("0/"),"Unexpected CT level")
        return self.path/"1"/key[2:]


def native(exe, scan, mesh, case, work):
    y,x = case["origin"]
    require(not (scan/".zmetadata").exists(),"Use the clean sparse cache")
    params = [exe,"-v",scan,"-s",mesh,"-g",0,"--scale",1,"--cache-gb",1,"-n",1,
              "--slice-step",1,"--voxel-size",2.399,"--voxel-unit","micrometer","--pyramid",1,
              "--strict-scale","--surface-interpolation","linear","--flip-normals",
              "--crop-x",x,"--crop-y",y,"--crop-width",640,"--crop-height",640,
              "--zarr-output",work/"stack.zarr"]
    path = work/"render.log"
    with path.open("xb") as log:
        subprocess.run(list(map(str,params)),stdout=log,stderr=subprocess.STDOUT,check=True)
    text = path.read_text(errors="replace")
    require("Flip normals: on" in text and "Error:" not in text and "Warning:" not in text,
            "Check render.log before using the render")
    image = np.zeros((640,640),np.uint8)

    def visit(r,c,block,key,present):
        require(present and block.shape==(1,128,128),"Missing native plane")
        image[r:r+128,c:c+128] = block[0]

    check_stack(work/"stack.zarr",[1,640,640],PITCH["fine"],visit)
    require(sha(image.tobytes())==case["center"],"Native pixels differ from the reference run")
    return image


def compare(case, study, args, work):
    work.mkdir(parents=True)
    cache = args.cache
    segment = case["id"]
    meshes = verified_manifest()[segment]["meshes"]
    for entry in meshes.values():
        bring(cache,entry["key"]+"/",entry["sha256"],args.fetch)
    bring(cache,"",case["grid"],args.fetch)
    bring(cache,case["arch_prefix"],case["archive"],args.fetch)
    bring(cache,study["scan"],case["fine"],args.fetch)
    bring(cache,study["other"],case["high"],args.fetch)
    mesh = restore_pair(segment,work/"restored",cache)/Path(meshes["fine"]["key"]).name
    first = grid(mesh)
    second = grid((cache/next(iter(case["grid"]))).parent)
    n,m = np.asarray(first.shape[:2]),np.asarray(second.shape[:2])
    require(n.tolist()==case["shape_fine"] and m.tolist()==case["shape_other"],"Wrong grid")
    offset = (n/(2*STEP)).astype("f").astype(float)-(np.floor(n/STEP+.5)-1)*.5
    require(offset.tolist()==case["offset"],"Wrong origin")
    rc = np.indices((640,640)).reshape(2,-1).T+case["origin"]
    knots = (rc+offset)*STEP
    # Link the two public TIFXYZ grids by their half-pixel resize convention.
    xyz,_ = chart_coordinates(knots,first)
    other,_ = chart_coordinates((knots+.5)*m/n-.5,second)
    scan = cache/study["scan"]
    direct,_ = linear_ct(xyz,scan,case["fine"],progress=0)
    pins = {"0/"+k[2:]:v for k,v in case["high"].items()}
    reference,_ = linear_ct((other-.5)/2,LevelOne(cache/study["other"]),pins,progress=0)
    target = reference.reshape(640,640)
    old = knots*20-.5
    start,stop = np.floor(old.min(0)).astype(int)-10,np.ceil(old.max(0)).astype(int)+11
    published = archive(cache/case["arch_prefix"],case["archive"],start,stop)
    cubic = ndimage.map_coordinates(published,(old-start).T,order=3,mode="mirror").clip(0,255)
    data = {"direct":direct.reshape(640,640),"cubic":cubic.reshape(640,640)}
    shift = fit(data["cubic"],target)
    require(list(shift)==case["shift"],"Perimeter shift differs from the frozen fit")
    if args.renderer is not None:
        data["fresh"] = native(args.renderer,scan,mesh,case,work)
        require(np.max(np.abs(data["fresh"]-data["direct"]))<=1,"Check native versus direct CT")
    result = dict(id=segment,origin=case["origin"],shift=shift,
                  zero=score(data,target,(0,0)),fitted=score(data,target,shift))
    for mode in ("zero","fitted"):
        for key,value in result[mode].items():
            require(abs(value-case["controls"][mode][key])<1e-8,f"Unexpected {mode} score for {key}")
    if args.save:
        with (work/"fields.npz").open("xb") as f:
            np.savez_compressed(f,**data,target=target,shift=shift)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",help="Example: 20260225160055-h1. Use all to repeat every field.")
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true",help="Download missing public inputs into cache")
    parser.add_argument("--renderer",type=Path,help="Also run the pinned Villa renderer")
    parser.add_argument("--save",action="store_true",help="Keep a private NPZ of the registered fields")
    args = parser.parse_args()
    blob = Path(__file__).with_name("detail-pins.json.gz").read_bytes()
    require(sha(blob)==PIN,"Unexpected source list")
    study = json.loads(gzip.decompress(blob))
    names = sorted(study["cases"]) if args.site=="all" else [args.site]
    if not set(names)<=study["cases"].keys():
        parser.error("Choose all or "+", ".join(sorted(study["cases"])))
    require(not args.output.exists(),"Use a new output directory")
    records = {}
    for name in names:
        print("Checking",name,flush=True)
        records[name] = compare(study["cases"][name],study,args,args.output/name)
        print(name,records[name],flush=True)
    means = {k:{method:float(np.mean([r[k][method] for r in records.values()]))
                for method in next(iter(records.values()))[k]} for k in ("zero","fitted")}
    report = dict(plan=study["plan"],shift_lock=study["fit"],program=file_hash(__file__),
                  renderer=file_hash(args.renderer) if args.renderer else None,
                  fields=records,means=means)
    write_json(args.output/"agreement.json",report)
    print("Signed fine-detail agreement",means)


if __name__=="__main__":
    main()
