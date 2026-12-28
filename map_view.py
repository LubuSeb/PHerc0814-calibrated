"""Make one self-contained browser view of a registered CT and model bundle.

The field must be the matching 384-square fine preview made by first_look.py.
The TIFF files remain the numerical product. This view uses their 8-bit codes.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import imagecodecs
import numpy as np

import gallery
from canonical import file_hash
from oracle import chart_coordinates
from read_map import read_bundle
from coordinates import geometry, grid_at, STEP
from windows import Plan, require, sha

HERE = Path(__file__).parent
SIDE = 512


def section(field, view, plan, step):
    """Tie both displayed lines to a pinned native center and actual 3-D grid."""
    plot = gallery.plate(field, None)
    seg = plan.segment
    require(plot["segment"]==seg and plot["resolution"]=="fine" and plot["plane"]==54
            and np.array_equal(plot["origin"], plan.point-128), "Wrong 384-square field")
    origin = np.subtract(plot["origin"], plan.base)
    y, x = origin
    center = view["center"][y:y+384, x:x+384]
    reference = json.loads((HERE/"atlas-reference.json").read_bytes())[seg+"-fine"]
    require(center.shape==(384,384) and sha(center.tobytes())==reference["render"],
            "Center differs from the native example")
    grid = grid_at(field / "restored", seg, "fine")
    require(np.array_equal(grid.shape[:2], plan.knots), "Unexpected grid shape")
    coords = np.array(plot["surface"])[:, ::-1] + origin
    xyz, _ = chart_coordinates((coords + plan.base + plan.offset)*step, grid)
    line = np.column_stack((np.array(plot["xy"]) + plot["xyStart"],
                            np.full(len(xyz), plot["z"])))
    require(np.max(np.abs(xyz-line))<1e-4, "Surface trace does not match the scan")
    focus = int(np.argmin(np.sum((coords-origin-191.5)**2, axis=1)))
    return dict(z=plot["z"], width=plot["width"], origin=plot["xyStart"],
                xy=plot["xy"], surface=coords[:, ::-1].tolist(), focus=focus,
                image=plot["sources"]["xy"]), grid


def raster_check(grid, plan, step, view):
    """Match the native choice of cell, even if float32 lands on a boundary."""
    require(step == STEP, "Unexpected sampling step")
    _, _, inside = geometry(grid, plan.base, plan.shape, plan.offset)
    count = json.loads((HERE/"support.json").read_bytes())[plan.segment]
    require(int(inside.sum())==count["example" if plan.example else "fine"]["centers"]
            and not view["input_support"][~inside].any() and not view["valid"][~inside].any(),
            "Native raster support and mesh disagree")
    probes = []
    if not plan.example and plan.segment=="20260225160055":
        for row in (2107,2177,2184,8039,8194):
            for col in (7335,7336):
                require(bool(inside[row,col])==(col==7335), "Unexpected boundary")
                probes.append([col,row,col==7335])
    return probes


def reduction(a):
    """2x2 display means. Hide mixed support at every overview level."""
    h, w = a.shape[:2]
    b = np.pad(a, ((0,h%2),(0,w%2),(0,0)), mode="edge")
    pieces = [b[dy::2, dx::2] for dy in (0,1) for dx in (0,1)]
    out = np.empty_like(pieces[0])
    for k in (0, 1):
        total = sum(v[...,k].astype("u2") for v in pieces)
        out[...,k] = (total+2)//4
    bits = out[...,2]
    bits[:] = pieces[0][...,2]
    for v in pieces[1:]:
        bits &= v[...,2]
    out[...,1][(bits & 1)==0] = 0
    return out


def tiles(pixels):
    """Yield losslessly encoded, offset-indexed records. No remote tile server."""
    a = pixels
    level = 0
    while True:
        for y in range(0,a.shape[0],SIDE):
            for x in range(0,a.shape[1],SIDE):
                p = np.ascontiguousarray(a[y:y+SIDE,x:x+SIDE])
                data = imagecodecs.png_encode(p, level=3)
                require(np.array_equal(imagecodecs.png_decode(data),p), "PNG readback")
                key = f"t{level}-{x//SIDE}-{y//SIDE}"
                yield key, level, p.shape[0]*p.shape[1], base64.b64encode(data).decode("ascii")
        if max(a.shape[:2])<=SIDE:
            break
        a = reduction(a)
        level += 1


def write(folder, field, output):
    reg = json.loads((folder/"maps/registration.json").read_bytes())
    plan = Plan(reg["segment"], reg["example"])
    view = read_bundle(folder, start=(0,0), size=tuple(plan.shape))
    step = reg["step"]
    trace, grid = section(field, view, plan, step)
    edges = raster_check(grid, plan, step, view)
    known = view["valid"]
    strict = view["conservative"]
    require(np.any(strict) and not np.any(strict & ~known), "Unexpected support")
    y, x = plan.point-plan.base
    require(np.all(strict[y:y+128,x:x+128]), "Missing demonstration core")
    packed = np.empty((*plan.shape,3), dtype="u1")
    packed[...,0] = view["center"]
    packed[...,1] = view["score"]
    packed[...,2] = view["coverage"] + 8*strict.astype("u1") + 16*view["input_support"].astype("u1")
    h,w = plan.shape
    # Prefer the nearest real mask boundary to the demonstration center.
    # This choice depends only on support. It never uses the model values.
    def nearest(mask):
        best = None
        for row in range(0,h,512):
            r,c = np.nonzero(mask[row:row+512])
            if not len(r):
                continue
            r += row
            d = (r-y-64)**2+(c-x-64)**2
            j = d.argmin()
            best = min(best or (np.inf,0,0), (int(d[j]), int(c[j]), int(r[j])))
        return list(best[1:]) if best else None

    picks = dict(core=[int(x)+64,int(y)+64], missing=nearest(~known), limited=nearest(known & ~strict))
    tests = []
    for pos in picks.values():
        if pos:
            c,r = pos
            tests.append([c,r,*packed[r,c].tolist()])
    meta = dict(segment=plan.segment, example=plan.example, width=int(w), height=int(h),
                side=SIDE, level=max(0,(int(max(w,h))-1).bit_length()-9),
                base=plan.base.tolist(), offset=plan.offset.tolist(), step=step,
                pixel_to_uv=reg["pixel_to_uv"], total=int(known.sum()), guarded=int(strict.sum()),
                section=trace, grid=grid.tolist(), picks=picks, checks=tests, edges=edges,
                source=file_hash(folder/"bundle.json"))
    del view, strict, known
    html = (HERE / "map.html.in").read_text(encoding="utf-8")
    html = html.replace("__STYLE__", (HERE / "map.css").read_text(encoding="utf-8"))
    html = html.replace("__PROGRAM__", (HERE / "map.js").read_text(encoding="utf-8"))
    text = json.dumps(meta,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html = html.replace("__META__", text)
    before, after = html.split("__TILES__")
    output.parent.mkdir(exist_ok=True,parents=True)
    require(not output.exists(), "Use a fresh HTML file")
    digest = hashlib.sha256()
    counts = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "map.html"
        with path.open("xb") as stream:
            def emit(s):
                b = s.encode("utf-8")
                stream.write(b)
                digest.update(b)
            emit(before)
            for key, level, n, data in tiles(packed):
                emit('<script type="application/octet-stream" id="'+key+'">'+data+'</script>\n')
                counts[level] = counts.get(level,0)+n
            emit(after)
        require(counts[0]==h*w and max(counts)==meta["level"], "Missing overview level")
        require(file_hash(path)==digest.hexdigest() and not output.exists(), "Incomplete view")
        path.rename(output)
    print(plan.segment, counts, meta["picks"], digest.hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--field", type=Path, required=True, help="first_look.py fine preview directory")
    p.add_argument("--output", type=Path, required=True, help="New .html path")
    args = p.parse_args()
    require(args.output.suffix.lower()==".html", "Expected .html")
    write(args.bundle, args.field, args.output)
