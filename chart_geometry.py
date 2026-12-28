"""Support and local geometric cautions on the complete native March charts.

The bend check considers all modeled depths, including a continuous interval
between planes. It samples raster centers only. Neighboring centers can still
belong to different sheets or involve self-overlap.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from context import PITCH, vertices, losses
from restore import verified_manifest
from support import block_digest
from windows import publish, require, sha

HERE = Path(__file__).resolve().parent


def starts(n):
    require(n >= 256, "Expected a full raster dimension")
    return sorted(set(range(0,n-255,128)) | {n-256})


def axes(grid):
    knots = np.asarray(grid.shape[:2])
    shape = np.floor(knots/PITCH+.5).astype(int)
    offset = np.asarray(knots/(2*PITCH),np.float32).astype(float)-(shape-1)*.5
    y,x = [((np.arange(n)+d)*PITCH).astype("f").astype(float) for n,d in zip(shape,offset)]
    return y,x


def projected(grid, y, x):
    valid = np.all(np.isfinite(grid) & (grid>=0),axis=-1)
    cells = valid[1:,1:] & valid[1:,:-1] & valid[:-1,1:] & valid[:-1,:-1]
    require(y[0]>=0 and x[0]>=0 and y[-1]<len(valid) and x[-1]<valid.shape[1],"Mesh bounds")
    return np.pad(cells,((0,1),(0,1)))[np.ix_(y.astype(int),x.astype(int))]


def local_losses(grid, normal, y, x):
    # A degenerate derivative cannot support an all-clear result. Isolate that
    # position without losing the diagnostic for its neighbors.
    try:
        return losses(grid,normal,y,x)
    except ValueError as exc:
        if str(exc) not in ("Undefined normal within a model window","Degenerate base cell"):
            raise
        if len(y)==1:
            return np.array([4],dtype=np.uint8)
        m = len(y)//2
        return np.concatenate([local_losses(grid,normal,y[:m],x[:m]),
                               local_losses(grid,normal,y[m:],x[m:])])


def inspect(grid, normal, show=False):
    yy,xx = axes(grid)
    mask = projected(grid,yy,xx)
    caution = np.zeros_like(mask,dtype="u1")
    for first in range(0,len(yy),128):
        r,c = np.where(mask[first:first+128])
        for begin in range(0,len(r),65536):
            rng = slice(begin,begin+65536)
            a,b = first+r[rng],c[rng]
            caution[a,b] = local_losses(grid,normal,yy[a],xx[b])
        if show and first%2048==0:
            print("Projected",first,"of",len(yy),"rows",flush=True)
    return mask,caution


def footprints(code):
    h,w = code.shape
    ys,xs = starts(h),starts(w)
    result = np.zeros((len(ys),len(xs)),np.int32)
    # A shortened stride at the last start is included explicitly.
    for j,y in enumerate(ys):
        v = code[y:y+256].sum(axis=0,dtype=np.int32)
        t = np.r_[0,np.cumsum(v,dtype=np.int32)]
        result[j] = t[np.array(xs)+256]-t[xs]
    return result


def union(shape, selected):
    ys,xs = map(starts,shape)
    require(selected.shape==(len(ys),len(xs)) and selected.dtype==bool,"Bad window selection")
    exposure = np.zeros(shape,dtype=bool)
    for i,j in zip(*np.where(selected)):
        y,x = ys[i],xs[j]
        exposure[y:y+256,x:x+256] = True
    return exposure


def summarize(valid, caution):
    require(valid.dtype==bool and valid.shape==caution.shape,"Bad chart")
    require(caution.dtype==np.uint8 and caution.max()<=4 and not np.any(caution[~valid]),
            "Invalid local test state")
    live = footprints(valid)
    bad = footprints(caution>0)
    excluded = union(valid.shape,(live!=256**2)|(bad>0))
    y,x = np.nonzero(caution)
    points = np.column_stack([y,x,caution[y,x]]).astype("<i4")
    codes = np.bincount(caution.ravel(),minlength=5)
    return dict(shape=list(valid.shape),eligible=int(valid.sum()),complete=int((~excluded & valid).sum()),
                mask=sha(np.packbits(valid).tobytes()),caution=sha(points.tobytes()),suspect=len(y),
                local_counts=[int(v) for v in codes[1:]],
                grid_windows=int(live.size),intersect=int((live>0).sum()),
                whole=int((live==256**2).sum()),touch=int((bad>0).sum()),
                touch_pixels=int(np.count_nonzero(union(valid.shape,bad>0)&valid)),
                passing=int(np.count_nonzero((live==256**2)&(bad==0))))


def compute(sid, restored, path):
    spec = verified_manifest()[sid]
    mesh = restored/sid/Path(spec["meshes"]["fine"]["key"]).name
    plan = SimpleNamespace(segment=sid,knots=spec["grid_rc"])
    grid,n = vertices(plan,mesh)
    mask,caution = inspect(grid,n,True)
    result = summarize(mask,caution)
    table = json.loads((HERE/"support.json").read_bytes())[sid]["fine"]
    blocks = [(y,x) for y in range(0,len(mask),128) for x in range(0,mask.shape[1],128)
              if mask[y:y+128,x:x+128].any()]
    require(len(blocks)==table["blocks"] and block_digest(blocks)==table["digest"]
            and result["eligible"]==table["centers"],"Mismatch with chart support")
    y,x = np.nonzero(caution)
    points = np.column_stack([y,x,caution[y,x]]).astype("<i4")
    values = dict(segment=np.asarray(sid),packed=np.packbits(mask),points=points,
                  summary=np.asarray(json.dumps(result,sort_keys=True)))
    publish(path,lambda fp:np.savez_compressed(fp,**values))
    print(sid,result,flush=True)
    return result


def read(path, sid, expected):
    with np.load(path,allow_pickle=False) as t:
        require(str(t["segment"])==sid and json.loads(str(t["summary"]))==expected,
                "Unexpected chart or screening result")
        h,w = expected["shape"]
        raw,pts = t["packed"], t["points"]
        require(raw.dtype==np.uint8 and raw.shape==((h*w+7)//8,) and
                pts.dtype==np.dtype("<i4") and pts.shape==(expected["suspect"],3),
                "Invalid tile or exposure table")
        require(sha(raw.tobytes())==expected["mask"] and sha(pts.tobytes())==expected["caution"],
                "Changed chart data")
    mask = np.unpackbits(raw,count=h*w).view(bool).reshape(h,w)
    caution = np.zeros((h,w),np.uint8)
    y,x,flags = pts.T
    caution[y,x] = flags
    require(summarize(mask,caution)==expected,"Inconsistent mask statistics")
    return mask,caution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("--restored",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path,help="New .npz file")
    args = parser.parse_args()
    require(not args.output.exists(),"Use a new file")
    compute(args.segment,args.restored,args.output)


if __name__=="__main__":
    main()
