"""Build the offline archive locator from original full TIFFs and complete charts.

Use one --pair ID TIFF MAPS per surface. MAPS is the folder containing
registration.json from chart_export.py. No prediction is recomputed.
Keep Chart-ID.html next to the result to enable direct navigation.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import imagecodecs
import numpy as np

from chart_export import reference
from chart_view import CASE
from check_catalog import manifest
from coordinates import grid_at
from find_point import axes, check_map, domain
import patch_inputs
from read_chart import read_chart
from restore import verified_manifest
from windows import publish, require, sha

HERE = Path(__file__).parent
SIGNAL, VALID, CONTEXT, BEND = 1,2,4,8


def encode(data):
    return base64.b64encode(data).decode("ascii")


def budgets(table):
    """MiB for every single or adjacent pair of 128-pixel tiles on either axis."""
    h,w = [(n+127)//128 for n in table["shape"]]
    groups = [set(record[1:]) for record in table["tiles"]]
    require(len(groups)==h*w,"Invalid block index")
    result = np.zeros((2*h-1,2*w-1),np.uint8)
    for i in range(len(result)):
        for j in range(result.shape[1]):
            items = set()
            for r in range(i//2,(i+1)//2+1):
                for c in range(j//2,(j+1)//2+1):
                    items.update(groups[r*w+c])
            size = 2*len(items)
            require(size<=255,"Block budget does not fit")
            result[i,j] = size
    return dict(columns=result.shape[1],data=encode(result))


def examples(sid, panel, live, occupied, transfer):
    src = (HERE/"evidence/six-views.json").read_bytes()
    require(sha(src)==CASE, "Unexpected example metadata")
    start = json.loads(src)[sid]["start"]
    old = [int(g["original"][v+192]) for g,v in zip(transfer,start)]
    require(occupied[tuple(old)], "No matching example point")
    options = dict(example=old)
    for name,q in [("gap",live&~occupied),("limited",occupied&(panel[:,:,2]&CONTEXT==0))]:
        r,c = np.where(q)
        require(len(r)>0,"Missing selection")
        # Prefer an interior point beside a change, deterministic across platforms.
        index = int(np.argmin((r-old[0])**2+(c-old[1])**2))
        options[name] = [int(r[index]),int(c[index])]
    if sid=="20260225160055":
        require(live[1270,200] and not occupied[1270,200],"Unexpected edge identity")
        options["gap"] = [1270,200]
    return options


def companion(grid):
    raw = np.ascontiguousarray(grid,dtype="<f4")
    require(0<raw.shape[0]<=500 and 0<raw.shape[1]<=500 and raw.shape[2:]==(3,)
            and np.isfinite(raw).all() and np.array_equal(grid,raw), "Expected XYZ vertices")
    return dict(rows=raw.shape[0],cols=raw.shape[1],sha256=sha(raw.tobytes()),data=encode(raw))


def may_surface(sid, shape, cache, fetch):
    """Include only published, hash-pinned May meshes. No extrapolation."""
    if cache is None:
        return None
    from location_inputs import database
    from preview import bring
    from detail import grid
    item = database()["charts"].get(sid)
    if item is None:
        return None
    require(list(shape)==item["shape_fine"],"Mismatched paired chart")
    bring(cache,"",item["grid"],fetch)
    array = grid((cache/next(iter(item["grid"]))).parent)
    require(list(array.shape[:2])==item["shape_other"],"Wrong May dimensions")
    return companion(array)


def prepare(sid, original, folder, restored, table, may_cache=None, fetch=False):
    require(sid in verified_manifest(), "Unknown segment")
    old = check_map(original,sid)
    h,w = old.shape
    grid = grid_at(restored,sid,"fine")
    rh,rw = grid.shape[:2]
    august = grid_at(restored,sid,"coarse")
    require(august.shape==grid.shape,"Paired August shape mismatch")
    may = may_surface(sid,(rh,rw),may_cache,fetch)
    occupied,cells = domain(sid)
    require((rh*20,rw*20)==(h,w),"Unexpected prediction dimensions")
    a = axes(sid)
    index = np.ix_(a[0]["nearest"],a[1]["nearest"])
    shape = reference(sid)["shape"]
    data = read_chart(folder,[0,0],shape,basic=True)
    require(data["segment"]==sid and data["completion_checked"],"Incomplete chart or wrong segment")
    live = cells.repeat(20,0).repeat(20,1)
    valid = data["valid"][index]
    complete = data["context"][index]
    bend = data["bend"][index]>0
    require(np.array_equal(live,valid) and not (occupied&~live).any(), "Unmatched geometry")
    flags = occupied*SIGNAL + valid*VALID + complete*CONTEXT + bend*BEND
    panel = np.stack((old,data["score"][index],flags.astype(np.uint8)),axis=-1)
    registration = data["registration_sha256"]
    del data
    png = imagecodecs.png_encode(panel,level=5)
    require(np.array_equal(imagecodecs.png_decode(png),panel), "Lossless panel readback")
    probes = examples(sid,panel,live,occupied,a)
    source = manifest()["segments"][sid]["assets"]["march_prediction"]
    # Keep mapper tables separate from image channels. Inputs use exactly
    # the nominal archive centers, so bookmarking needs only that mesh.
    probes_with_edges = list(probes.values())+[[0,0],[h-1,w-1]]
    checks = [[r,c,*panel[r,c].tolist()] for r,c in probes_with_edges]
    record = dict(id=sid,h=h,w=w,source=source["url"],sourceHash=source["sha256"],
                  archiveCount=int(occupied.sum()),completeCount=int(complete.sum()),
                  mesh=encode(np.ascontiguousarray(grid,dtype="<f4")),
                  meshHash=sha(np.ascontiguousarray(grid,dtype="<f4").tobytes()),
                  august=companion(august),may=may,
                  rows=rh,cols=rw,mask=sha(panel[:,:,2].tobytes()),
                  registration=registration,pixels=sha(panel.tobytes()),checks=checks,
                  nearest=[q["nearest"].tolist() for q in a],
                  edges=[q["limits"].tolist() for q in a],picks=probes,
                  costs=budgets(table[sid]["fine"]),png=encode(png))
    print(sid,registration,record["archiveCount"],record["completeCount"],probes,len(png),
          record["pixels"],flush=True)
    return record


def build(sources, restored, output, may_cache=None, fetch=False):
    require(not fetch or may_cache is not None,"--fetch-may requires --may-cache")
    require(output.suffix.lower()==".html" and len(sources)>0 and
            len(sources)==len({v[0] for v in sources}),"Expected distinct sources and an HTML output")
    table = patch_inputs.read()
    template = (HERE/"pin.html.in").read_text(encoding="utf-8")
    template = template.replace("__STYLE__",(HERE/"pin.css").read_text(encoding="utf-8"))
    program = (HERE/"pin.js").read_text(encoding="utf-8")
    shared = (HERE/"scanner.js").read_text(encoding="utf-8")
    require(program.count("/* SCANNER */")==1,"Missing CT link code")
    template = template.replace("__PROGRAM__",program.replace("/* SCANNER */",shared))
    require(template.count("__BUNDLE__")==1,"Bad template")
    before,after = template.split("__BUNDLE__")
    def write(f):
        f.write(before.encode("utf-8"))
        f.write(b"[")
        for i,(sid,original,path) in enumerate(sorted(sources)):
            record = prepare(sid,Path(original),Path(path),restored,table,may_cache,fetch)
            blob = json.dumps(record,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode()
            require(b"<" not in blob, "Unexpected embedded data")
            if i:
                f.write(b",")
            f.write(blob)
        f.write(b"]")
        f.write(after.encode("utf-8"))
    publish(output,write)
    with output.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(2**20), b""):
            h.update(block)
    print("Archive locator",len(sources),output.stat().st_size,h.hexdigest())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair",action="append",nargs=3,metavar=("ID","TIFF","MAPS"),required=True)
    parser.add_argument("--restored",type=Path,required=True,help="Parent of corrected mesh pairs")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--may-cache",type=Path,help="Also use published May geometry from this cache")
    parser.add_argument("--fetch-may",action="store_true",help="Fetch missing May mesh files only")
    args = parser.parse_args()
    build(args.pair,args.restored,args.output,args.may_cache,args.fetch_may)
