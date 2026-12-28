"""Repeat the matched-input check at both initial Scan-bridge locations on 055.

Provide the corrected 109-plane ZIP and a cache for the original March
stack. No network access without --fetch. The default hashes model inputs.
Supply --villa, --weights and --tiles to repeat both CPU predictions.
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import archive_center
import assemble
import canonical
from chart_key import coordinates, covered, filtered
import find_point
from read_stack import crop
from render import cache_file
from windows import Plan, OFFSETS, publish, require, sha

SID = "20260225160055"
ORIGINS = ((1180, 1680), (1800, 1360))
MODES = ("archive", "native")


def layout(draw):
    p = Plan(SID)
    pos = ORIGINS[draw-1]
    ratio = p.canvas/(20*p.knots)
    require((ratio.round()==4).all(), "Expected an even four-pixel filter on both axes")
    low = np.floor((np.asarray(pos)+.5)*ratio-.5).astype(int)-2
    high = np.ceil((np.asarray(pos)+383.5)*ratio-.5).astype(int)+2
    yx = low//128*128
    stop = (high+127)//128*128
    require((yx>=128).all() and (stop+128<=p.canvas).all(), "Unexpected edge or terminal window")
    starts = [(r, c) for r in range(yx[0]-128, stop[0], 128)
              for c in range(yx[1]-128, stop[1], 128)]
    return yx, stop, starts


class Archive:
    """Only request original slabs needed by these two crops."""
    def __init__(self, base, fetch, raster=False):
        self.raster = raster
        self.blocks = {}
        self.plan = Plan(SID)
        self.spec = archive_center.reference(SID)
        self.base = Path(base) / self.spec["prefix"]
        self.fetch = fetch
        self.used = set()
        desc = json.loads(self.get("0/.zarray", self.spec["header"]))
        require(desc == dict(zarr_format=2, shape=[109, *(20*self.plan.knots).tolist()],
                             chunks=[109,128,128], dtype="|u1", compressor=None,
                             fill_value=0, order="C", filters=None, dimension_separator="/"),
                "Unexpected archive layout")
        self.block = functools.lru_cache(maxsize=24)(self._block)
        self.tile = functools.lru_cache(maxsize=40)(self._tile)

    def get(self, name, pin):
        if self.fetch:
            cache_file(self.base, name, pin, self.spec["prefix"])
        body = (self.base/name).read_bytes()
        require(sha(body)==pin, f"Wrong source block {name}")
        self.used.add(name)
        return body

    def _block(self, r, c):
        key = f"0/0/{r}/{c}"
        pin = self.spec["keys"].get(key)
        if pin is None:
            return np.zeros((62,128,128), np.uint8)
        return np.frombuffer(self.get(key,pin), np.uint8).reshape((109,128,128))[23:85]

    def _tile(self, r, c):
        ij = np.asarray([r,c])[:,None] + np.arange(128,dtype=float)
        step = float(np.float32(2.399/187.24))
        # The primary enlargement protocol rounds the step, then evaluates
        # the affine map in double precision. The optional sensitivity run
        # reproduces the renderer's extra float32 rounding of knot coordinates.
        knots = (ij+self.plan.offset[:,None])*step
        if self.raster:
            knots = knots.astype(np.float32).astype(float)
        rc = knots*20-.5
        a = np.floor(rc[:,0]).astype(int)-18
        b = np.ceil(rc[:,-1]).astype(int)+19
        require((a>=0).all() and (b<=20*self.plan.knots).all(), "Archive crop outside the grid")
        x = np.empty((62, *(b-a)), np.uint8)
        for i in range(a[0]//128, (b[0]+127)//128):
            for j in range(a[1]//128, (b[1]+127)//128):
                start = np.array([i,j])*128
                y0,x0 = np.maximum(start,a)
                y1,x1 = np.minimum(start+128,b)
                x[:,y0-a[0]:y1-a[0],x0-a[1]:x1-a[1]] = self.block(i,j)[
                    :,y0-start[0]:y1-start[0],x0-start[1]:x1-start[1]]
        points = np.meshgrid(*(rc-a[:,None]), indexing="ij")
        signal = x.any(axis=0)
        valid = ndi.map_coordinates(signal.astype("u1"),points,order=0).astype(bool)
        # A local stencil count is useful, but the spline prefilter can
        # depend on every value in this padded input, including zeros.
        footprint = np.lib.stride_tricks.sliding_window_view(signal,(4,4)).all(axis=(-1,-2))
        j,i = np.floor(rc-a[:,None]).astype(int)-1
        self.blocks[int(r),int(c)] = dict(missing=int((~signal).sum()), positions=int(signal.size),
                                           blank=int((~valid).sum()), weak=int((~footprint[np.ix_(j,i)]).sum()))
        result = np.zeros((62,128,128),np.uint8)
        for n,plane in enumerate(x):
            adjusted = plane.astype(np.float32) + np.float32(.5)*(plane>0)
            yy = ndi.map_coordinates(adjusted,points,order=3)
            result[n] = np.where(valid,np.rint(yy).clip(0,255),0)
        return result


def sources(archive, stack, draw):
    lo, stop, starts = layout(draw)
    origin = lo-128
    data = crop(stack, origin.tolist(), (stop+128-origin).tolist())
    require(data["segment"]==SID and data["mode"]=="fine" and
            list(data["input_slice"])==[23,85], "Expected the March 055 depth archive")
    slab = data["depth_zyx"][23:85]
    for r,c in starts:
        y,x = (r,c)-origin
        old = np.empty((62,256,256),np.uint8)
        for dr,dc in OFFSETS:
            old[:,dr:dr+128,dc:dc+128] = archive.tile(r+dr,c+dc)
        yield (r,c), {"archive":old, "native":np.ascontiguousarray(slab[:,y:y+256,x:x+256])}


def recipe(weights):
    import torch
    return dict(code={f.name:canonical.file_hash(f) for f in (Path(__file__),Path(canonical.__file__),
                                                            Path(assemble.__file__))},
                villa=canonical.VILLA, architecture=canonical.ARCHITECTURE, weights=canonical.file_hash(weights),
                threads=torch.get_num_threads(), torch=str(torch.__version__), numpy=np.__version__,
                device="cpu", dtype="float32", mode="eval", clip=200, planes=[23,85])


def stored(folder, mode, start, raw, model, identity):
    path = folder / f"{mode}-{start[0]}-{start[1]}.npz"
    item = dict(sid=SID, mode=mode, start=list(start), pixels=sha(raw.tobytes()),
                recipe=identity)
    if not path.exists():
        p,mask = canonical.predict(raw,model)
        require(mask.dtype==bool and np.array_equal(mask,raw.any(0)), "Wrong input support returned by predictor")
        require(p.shape==(256,256) and p.dtype==np.float32 and 0<=p.min()<=p.max()<=1,
                "Invalid prediction returned by predictor")
        info = dict(**item, scores=sha(p.tobytes()))
        publish(path, lambda f: np.savez(f,info=json.dumps(info),scores=p))
    with np.load(path,allow_pickle=False) as t:
        p = t["scores"]
        require(p.shape==(256,256) and p.dtype==np.float32 and 0<=p.min()<=p.max()<=1 and
                json.loads(str(t["info"]))==dict(**item,scores=sha(p.tobytes())),
                f"Wrong prediction or recipe for {path.name}")
    return p, raw.any(axis=0)


def assemble_field(draw, tiles):
    lo, stop, starts = layout(draw)
    where = {k:i for i,k in enumerate(starts)}
    score = np.empty(stop-lo,np.float32)
    signal = np.empty(stop-lo,bool)
    for r in range(lo[0],stop[0],128):
        for c in range(lo[1],stop[1],128):
            indices = [where[r+a-128,c+b-128] for a,b in OFFSETS]
            y,x = (r,c)-lo
            area = np.s_[y:y+128,x:x+128]
            score[area],signal[area] = assemble.blend(tiles.__getitem__,indices)
    return score, signal


def project(draw, score, signal):
    p = Plan(SID)
    lo, stop, _ = layout(draw)
    require(np.array_equal(score.shape,stop-lo) and signal.shape==score.shape and signal.dtype==bool,
            "Unexpected score dimensions")
    at = coordinates(find_point.axes(SID),p.canvas)
    pos = ORIGINS[draw-1]
    local = [v[p:p+384]-a for v,p,a in zip(at,pos,lo,strict=True)]
    require(all(v.min()>=2 and v.max()<=n-3 for v,n in zip(local,score.shape)),
            "Filter reaches beyond the computed crop")
    return filtered((score*255).astype(np.uint8),local), covered(signal,local)


def compare_delivery(draw, mapped, folder):
    import chart_key
    spec = chart_key.manifest()["rows"][SID]
    codes, valid, ctx = chart_key.inputs(folder, SID, spec)
    y,x = ORIGINS[draw-1]
    lo, stop, _ = layout(draw)
    rc = coordinates(find_point.axes(SID),codes.shape)
    area = np.s_[lo[0]:stop[0],lo[1]:stop[1]]
    local = [p[v:v+384]-offset for p,v,offset in zip(rc,(y,x),lo)]
    actual = filtered(codes[area],local)
    if draw==2:
        require(spec["first"]==[y,x] and sha(actual.tobytes())==spec["answer"], "Unexpected delivered key")
    diff = np.abs(mapped.astype(float)-actual)
    return dict(exact=bool(np.array_equal(mapped,actual)), official_sha256=sha(actual.tobytes()),
                changed=int((diff>0).sum()), maximum=float(diff.max()), mean=float(diff.mean()),
                decision_pixels_changed=int(((mapped>.5)!=(actual>.5)).sum()),
                activity=int((actual>.5).sum()), context=int(covered(ctx[area],local).sum()),
                support=int(covered(valid[area],local).sum()))


def run(args):
    opts = [args.villa, args.weights, args.tiles]
    require(all(opts) or not any(opts), "Use --villa, --weights and --tiles together")
    require(not args.output.exists(), "Use a fresh JSON output name")
    model = None
    require(not args.chart or args.villa, "--chart compares CPU and delivered results. Also specify the inference options")
    identity = None
    if args.villa:
        model = canonical.network(args.villa, args.weights, threads=2)
        identity = recipe(args.weights)
        args.tiles.mkdir(parents=True,exist_ok=True)
    old = Archive(args.cache, args.fetch, args.raster)
    rows = []
    for draw in ([args.draw] if args.draw else (1,2)):
        record = dict(draw=draw, origin=ORIGINS[draw-1], windows=[])
        parts = {k:[] for k in MODES}
        if model is not None:
            record["cache_hits"] = {k:0 for k in MODES}
        record["incomplete"] = dict(archive=0,native=0,padded_archive=0,stencil=0)
        for start,raw in sources(old,args.stack,draw):
            info = dict(yx=start, inputs={k:sha(raw[k].tobytes()) for k in MODES})
            stats = [old.blocks[tuple(start+d)] for d in OFFSETS]
            info["missing"] = {k:int((~raw[k].any(0)).sum()) for k in MODES}
            info["missing"]["padded_archive"] = sum(t["missing"] for t in stats)
            info["missing"]["stencil"] = sum(t["weak"] for t in stats)
            for k,value in info["missing"].items():
                record["incomplete"][k] += int(value>0)
            if model is not None:
                for k in MODES:
                    prefix = "rounded" if args.raster and k=="archive" else k
                    cached = (args.tiles / f"{prefix}-{start[0]}-{start[1]}.npz").exists()
                    parts[k].append(stored(args.tiles,prefix,start,raw[k],model,identity))
                    record["cache_hits"][k] += int(cached)
                info["scores"] = {k:sha(parts[k][-1][0].tobytes()) for k in MODES}
            record["windows"].append(info)
            if len(record["windows"])%25==0:
                print("Draw",draw,"windows",len(record["windows"]),flush=True)
        if model is not None:
            data = {k:project(draw,*assemble_field(draw,parts[k])) for k in MODES}
            joint = data["archive"][1] & data["native"][1]
            record["common"] = int(joint.sum())
            record["fields"] = {}
            for k,(a,m) in data.items():
                record["fields"][k] = dict(pixels=sha(a.tobytes()), supported=int(m.sum()),
                                            active=int((a>.5).sum()), common_active=int(((a>.5)&joint).sum()))
            if args.chart:
                record["delivery"] = compare_delivery(draw,data["native"][0],args.chart)
                print("Fresh field versus delivered key",record["delivery"],flush=True)
            print("Draw",draw,"March predictions",record["fields"],flush=True)
        rows.append(record)
    result = dict(segment=SID, blocks=sorted(old.used), rows=rows, predictor=identity,
                  knot_precision="renderer" if args.raster else "analytic")
    body = (json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    publish(args.output,lambda f:f.write(body))
    print(sum(len(r["windows"]) for r in rows),"window pairs,",len(old.used)-1,
          "historical blocks plus header.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack",required=True,type=Path,help="Complete March 055 depth archive")
    parser.add_argument("--cache",required=True,type=Path,help="Directory for historical input files")
    parser.add_argument("--fetch",action="store_true",help="Retrieve missing archive blocks from public S3")
    parser.add_argument("--draw",type=int,choices=[1,2])
    parser.add_argument("--raster",action="store_true",help="Round knot coordinates as the renderer does")
    parser.add_argument("--chart",type=Path,help="Also compare to the extracted 055 key or full chart maps directory")
    parser.add_argument("--villa",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--tiles",type=Path,help="Dedicated resumable CPU prediction directory")
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())


if __name__=="__main__":
    main()
