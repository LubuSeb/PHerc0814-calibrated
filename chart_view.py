"""Build a self-contained split view of one complete March chart.

Use a generated archive_center.py file. The chart and the archive must be
from the same segment. All mouse readouts use full resolution. The pictures
use nearest archived centers, without the interpolation in six_views.py.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np

import archive_center
from canonical import file_hash
from chart_export import reference
from chart_geometry import footprints, union
from coordinates import geometry, grid_at
from read_chart import read_chart
from windows import MASKS, Plan, require, sha

HERE = Path(__file__).parent
SIDE = 512
CASE = "ca1709c05141cb92215b1313c49a3371b22eb9ed50a8bdaad69f60a92e68cf46"

# CT coordinates are checked separately from model output. Each question
# has its own mask. Scores of zero are allowed.
BASIC, CONTEXT, GRID, ARCHIVE, BEND, PRIOR, SEPARATE = (1,2,4,8,16,32,64)


def old_centers(plane, support, axes, inside):
    indices = [np.floor(axis*20).astype(int) for axis in axes]
    require(all(v.min()>=0 and v.max()<length for v,length in zip(indices,plane.shape)),
            "Archive lookup outside original chart")
    img = plane[np.ix_(*indices)]
    okay = (support[np.ix_(*indices)]!=0) & inside
    img[~okay] = 0
    return img,okay


def prior(s, flags):
    """The separation mask exists only on the two original CPU fields."""
    if s not in MASKS:
        return None
    plan = Plan(s)
    require(tuple(plan.shape)==flags.shape, "Mismatched prior chart")
    # Earlier selected cores never use a terminal stride. Each contributor
    # had complete geometry and CT support, even near a local bend.
    for (r,c),mark in zip(plan.cores,plan.flags):
        a = flags[r:r+128,c:c+128]
        require(((a&BASIC)!=0).all(), "Missing signal in a previous core")
        a[mark>0] |= PRIOR
        a[(mark==7)&((a&CONTEXT)!=0)] |= SEPARATE
    broad = int(np.count_nonzero(flags & PRIOR))
    tight = int(np.count_nonzero(flags & SEPARATE))
    expected = {"20260225160055":(20076050,20060840), "20260226123353":(14030093,13720868)}
    require((broad,tight)==expected[s], "Earlier mask coverage mismatch")
    return [int(plan.point[1])+64,int(plan.point[0])+64]


def pick(mask, center):
    """Nearest occurrence by distance, independent of prediction magnitude."""
    y,x = center
    best = None
    for start in range(0,len(mask),256):
        r,c = np.nonzero(mask[start:start+256])
        if r.size:
            r += start
            dist = (r-y)**2+(c-x)**2
            j = dist.argmin()
            cand = (int(dist[j]),int(r[j]),int(c[j]))
            if best is None or cand<best:
                best = cand
    return list(best[:0:-1]) if best else None


def prepare(folder, restored, archive):
    doc = json.loads((folder/"registration.json").read_bytes())
    s = doc["segment"]
    h,w = reference(s)["shape"]
    crop = read_chart(folder,(0,0),(h,w),basic=True)
    require(s==crop["segment"] and doc["counts"]["underweight"]==0, "Review underweight points")
    del crop["probability"], crop["selected"]  # Keep byte planes and masks only.
    grid = grid_at(restored,s,"fine")
    coarse = grid_at(restored,s,"coarse")
    require(grid.shape==coarse.shape and np.array_equal(grid[...,0]>=0,coarse[...,0]>=0),
            "Mesh pairing is incomplete")
    uv,_,inside = geometry(grid,(0,0),(h,w),crop["offset_yx"])
    require(int(inside.sum())==doc["counts"]["mesh"] and not crop["valid"][~inside].any()
            and not crop["center"][~inside].any(), "Unexpected support")
    valid,ctx,bend = crop["valid"],crop["context"],crop["bend"]!=0
    incomplete = (footprints(valid)!=256**2)|(footprints(bend)>0)
    require(np.array_equal(ctx,valid & ~union((h,w),incomplete)), "Context differs")
    image,seen = old_centers(*archive_center.load(archive,s),uv,inside)
    flags = valid.astype("u1") + CONTEXT*ctx.astype("u1") + GRID*inside.astype("u1")
    flags[seen] |= ARCHIVE
    flags[bend] |= BEND
    earlier = prior(s,flags)
    cases = (HERE/"evidence/six-views.json").read_bytes()
    require(sha(cases)==CASE, "Wrong linked examples")
    ex = json.loads(cases)[s]
    r,c = ex["start"]
    require(sha(crop["center"][r:r+384,c:c+384].tobytes())==ex["fields"]["native"],
            "Example is not registered at its measured position")
    focus = [c+192,r+192]
    require(ctx[focus[1],focus[0]], "Check masked focus")
    pins = dict(example=focus,limited=pick(valid & ~ctx,focus[::-1]),
                corner=pick(~inside,focus[::-1]),bend=pick(bend,focus[::-1]),earlier=earlier,
                gap=pick(inside & ~seen,focus[::-1]))
    planes = (image,crop["center"],crop["score"],flags)
    checks = [[x,y,*[int(a[y,x]) for a in planes]] for choice in pins.values() if choice for x,y in [choice]]
    metadata = dict(segment=s,source=file_hash(folder/"registration.json"),step=doc["step"],
                    offset=doc["offset_yx"],w=w,h=h,grid=grid.tolist(),paired=coarse.tolist(),side=SIDE,
                    level=max(0,(max(w,h)-1).bit_length()-9),counts=doc["counts"],checks=checks,
                    old=int(seen.sum()),calibrated_only=int((inside & ~seen).sum()),picks=pins)
    return metadata,planes


def reduce_images(images):
    """Use one common level of detail. Never average across an unsupported edge."""
    def quarters(a):
        h,w = a.shape
        b = np.pad(a,((0,h%2),(0,w%2)),mode="edge")
        return [b[i::2,j::2] for i in range(2) for j in range(2)]
    pieces = quarters(images[-1])
    bits = pieces[0].copy()
    caution = bits & BEND
    for item in pieces[1:]:
        bits &= item
        caution |= item & BEND
    bits |= caution
    result = []
    for image,bit in zip(images[:3],(ARCHIVE,GRID,BASIC)):
        value = sum(v.astype("u2") for v in quarters(image))
        a = ((value+2)//4).astype("u1")
        a[(bits & bit)==0] = 0
        result.append(a)
    return (*result,bits)


def encoded(images):
    level = 0
    while True:
        h,w = images[0].shape
        for y in range(0,h,SIDE):
            for x in range(0,w,SIDE):
                panel = np.concatenate([a[y:y+SIDE,x:x+SIDE] for a in images],axis=0)
                data = imagecodecs.png_encode(panel,level=3)
                require(np.array_equal(imagecodecs.png_decode(data),panel), "Lossless tile readback")
                key = f"t{level}-{x//SIDE}-{y//SIDE}"
                yield key,level,panel.size//4,base64.b64encode(data).decode("ascii")
        if max(h,w)<=SIDE:
            break
        images = reduce_images(images)
        level += 1


def save(info, planes, output):
    before,after = (HERE/"chart.html.in").read_text(encoding="utf-8").split("__TILES__")
    before = before.replace("__STYLE__",(HERE/"chart.css").read_text(encoding="utf-8"))
    before = before.replace("__META__",json.dumps(info,allow_nan=False,separators=(",",":")).replace("<",r"\u003c"))
    after = after.replace("__PROGRAM__",(HERE/"chart.js").read_text(encoding="utf-8"))
    require(not output.exists() and output.suffix.lower()==".html", "Use a fresh HTML file")
    output.parent.mkdir(exist_ok=True,parents=True)
    evidence = hashlib.sha256()
    counts = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"Chart.html"
        with path.open("xb") as file:
            def emit(text):
                v = text.encode("utf-8")
                file.write(v)
                evidence.update(v)
            emit(before)
            for key,level,n,data in encoded(planes):
                emit('<script type="application/octet-stream" id="'+key+'">'+data+'</script>\n')
                counts[level] = counts.get(level,0)+n
            emit(after)
        h,w = info["h"],info["w"]
        for k in range(info["level"]+1):
            require(counts[k]==h*w, "Missing tile")
            h,w = (h+1)//2,(w+1)//2
        require(max(counts)==info["level"] and file_hash(path)==evidence.hexdigest()
                and not output.exists(), "Incomplete chart view")
        path.rename(output)
    print(info["segment"],counts,info["picks"],output.stat().st_size,evidence.hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps",type=Path)
    p.add_argument("--restored",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    save(*prepare(args.maps,args.restored,args.archive),args.output)
