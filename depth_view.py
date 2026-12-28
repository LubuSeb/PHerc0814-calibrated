"""Explore one small depth stack at three March locations, or load your own crop.

Compare equal nominal extents on the same March surface. Cubic enlargement
is an estimate. Nearest archive shows the original byte at a nearby center.
A signed local orientation check is only defined here on the fresh mesh.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import archive_center
import depth_guard as guard
from canonical import file_hash
from render import cache_file, layer_reference
from restore import verified_manifest
from windows import publish, require, sha

HERE = Path(__file__).resolve().parent
CASES = (
    ("20260225160055", (3214,8131), "Fiber detail", 54),
    ("20260226123353", (4149,1727), "Outer planes", 96),
    ("20260226123353", (3520,2304), "Nearby control", 54),
)
SAMPLES = "99654cabf0994d55ec8097e148759b23e5e67e5a5bc6fe7a949d7bae2887552c"
N = 128


def registration(sid, start):
    ref = archive_center.reference(sid)
    h,w = ref["shape"][1:]
    knots = verified_manifest()[sid]["grid_rc"]
    full = layer_reference(sid,"fine")["shape"][1:]
    require([h,w]==[20*n for n in knots], "Different archival canvas")
    y,x = [20*guard.axis(n,m,a,N,"fine") for n,m,a in zip(knots,full,start,strict=True)]
    return y,x


def historical(sid,start,cache,fetch=False):
    """Load only the archival blocks used for nearest and cubic display."""
    ref = archive_center.reference(sid)
    dims = ref["shape"]
    points = registration(sid,start)

    def get(key,code):
        root = Path(cache)/ref["prefix"]
        if fetch:
            cache_file(root,key,code,ref["prefix"])
        body = (root/key).read_bytes()
        require(sha(body)==code,f"Unexpected archive input {key}")
        return body

    desc = json.loads(get("0/.zarray",ref["header"]))
    require(desc["shape"]==dims and desc["chunks"]==[109,128,128] and
            desc["compressor"] is None and desc["dtype"]=="|u1", "Unexpected public stack")
    lo = [max(0,int(np.floor(t[0]-.5))-18) for t in points]
    hi = [min(n,int(np.ceil(t[-1]-.5))+19) for t,n in zip(points,dims[1:],strict=True)]
    result = np.zeros((109,hi[0]-lo[0],hi[1]-lo[1]),np.uint8)
    read = []
    for y in range(lo[0]//128*128,hi[0],128):
        for x in range(lo[1]//128*128,hi[1],128):
            key = f"0/0/{y//128}/{x//128}"
            if key not in ref["keys"]:
                continue
            block = np.frombuffer(get(key,ref["keys"][key]),np.uint8).reshape(109,128,128)
            r,c = max(y,lo[0]),max(x,lo[1])
            b,a = min(y+128,hi[0]),min(x+128,hi[1])
            result[:,r-lo[0]:b-lo[0],c-lo[1]:a-lo[1]] = block[:,r-y:b-y,c-x:a-x]
            read.append(key)
    return dict(original=result,corner=np.array(lo,dtype="<i4"),blocks=np.array(read,dtype="<U32"))


def from_patch(path,root,cache,fetch=False):
    q = guard.inspect(path,root)
    require(q["mode"]=="fine" and q["support"].shape==(N,N), "Choose a 128 × 128 March crop")
    with np.load(path,allow_pickle=False) as t:
        values = t["depth_zyx"]
    return dict(fresh=values,projected=q["projected"],first=q["first_plane"],last=q["last_plane"],
                **historical(q["segment"],q["start_yx"],cache,fetch))


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def gap_mask(signal, q):
    """Warn if the nearest live column lies next to an empty cubic stencil site."""
    iy,ix = np.floor(q).astype(int)
    h,w = signal.shape
    out = np.zeros(iy.shape,bool)
    for r in range(-1,3):
        for c in range(-1,3):
            y,x = iy+r,ix+c
            out |= (y<0)|(x<0)|(y>=h)|(x>=w)
            out |= ~signal[y.clip(0,h-1),x.clip(0,w-1)]
    return out


def scene(sid,start,name,plane,fields):
    src = fields["original"]
    fresh = fields["fresh"]
    valid = fields["projected"]
    first,last = fields["first"],fields["last"]
    require(fresh.shape==(109,N,N) and src.shape[0]==109 and src.dtype==fresh.dtype==np.uint8,
            "Unexpected CT shape")
    require(valid.shape==first.shape==last.shape==(N,N) and valid.dtype==bool,
            "Unexpected geometry mask")
    require(np.all((first==-1)&(last==-1) | ((first>=0)&(first<=last)&(last<=108)&valid)),
            "Invalid depth interval")
    require(not np.any(fresh[:,~valid]), "Signal outside the chart")
    pos = registration(sid,start)
    ry,rx = [np.floor(axis).astype(int) for axis in pos]
    r,c = fields["corner"]
    raw = src[:,ry[:,None]-r,rx[None,:]-c]
    # The outermost canvas can overhang the historical canvas by a fraction
    # of one cell. Unsupported positions have no corresponding measurement.
    q = np.stack(np.meshgrid(pos[0]-.5-r,pos[1]-.5-c,indexing="ij"))
    near = raw.any(axis=0)
    beside_gap = near & gap_mask(src.any(axis=0),q)
    enlarged = np.zeros_like(fresh)
    for k,data in enumerate(src):
        sample = data.astype(float)
        sample[sample>0] += .5
        row = ndi.map_coordinates(sample,q,order=3,mode="mirror")
        enlarged[k] = np.where(near,np.rint(row).clip(0,255),0)
    return dict(segment=sid,start=list(start),name=name,plane=plane,
                y=ry.tolist(),x=rx.tolist(),fresh=encode(fresh),cubic=encode(enlarged),
                archive=encode(raw),near=encode(near),gap=encode(beside_gap),projected=encode(valid),
                first=encode((first+1).astype("u1")),last=encode((last+1).astype("u1")))


def packaged():
    path = HERE/"evidence"/"depth-examples.npz"
    require(file_hash(path)==SAMPLES,"Unexpected depth example package")
    result = []
    with np.load(path,allow_pickle=False) as t:
        for i in range(len(CASES)):
            prefix = f"{i}_"
            fields = {k[len(prefix):]:t[k] for k in t.files if k.startswith(prefix)}
            result.append(scene(*CASES[i],fields))
    return result


def build(dest,items):
    template = (HERE/"depth.html.in").read_text(encoding="utf-8")
    fields = json.dumps(items,ensure_ascii=True,separators=(",",":"),allow_nan=False)
    require("<" not in fields,"Unexpected data")
    src = template.replace("__STYLE__",(HERE/"depth.css").read_text(encoding="utf-8"))
    src = src.replace("__PROGRAM__",(HERE/"depth.js").read_text(encoding="utf-8"))
    require(src.count("__FIELDS__")==1 and dest.suffix.lower()==".html", "Expected an HTML output")
    html = src.replace("__FIELDS__",fields).encode("utf-8")
    publish(dest,lambda f:f.write(html))
    print("Depth comparison",len(items),"fields",len(html),"bytes",sha(html))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch",type=Path,help="One March 128-square patch.npz")
    parser.add_argument("--restored",type=Path,help="Defaults to restored/ beside the patch")
    parser.add_argument("--cache",type=Path,help="Original March stack cache")
    parser.add_argument("--fetch",action="store_true",help="Fetch missing historical blocks")
    parser.add_argument("--output",required=True,type=Path,help="New HTML file")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower()!=".html":
        parser.error("Choose a new .html file")
    if args.patch:
        if not args.cache:
            parser.error("--patch needs --cache with historical data or --fetch")
        sid,mode,start,_ = guard.check_crop(args.patch)
        arrays = from_patch(args.patch,args.restored or args.patch.parent/"restored",
                            args.cache,args.fetch)
        items = [scene(sid,start,"Selected crop",54,arrays)]
    else:
        if args.restored or args.cache or args.fetch:
            parser.error("Input options need --patch")
        items = packaged()
    build(args.output, items)


if __name__=="__main__":
    main()
