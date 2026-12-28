"""Repeat the March–May texture comparison at 24 externally chosen sites.

Use the original shift.json, the complete March 055 chart and unmodified
public raw data. The pinned positions and support checks fix all inclusions.
--site 1 runs only the first area. No detector, labels or GPU required.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

import archive_center
import detail
from find_point import check_map, reference
from preview import bring
from published_sites import SEGMENT, table, URL
from read_chart import read_chart
import sensitivity
from windows import publish, require, sha

HERE = Path(__file__).resolve().parent
LOCK = "b761098fac3c713db98632738d2be9fa159dca6f4728174bb42839cec768754c"


def load():
    blob = (HERE/"study/published-check.json.gz").read_bytes()
    require(sha(blob)==LOCK,"Unexpected published study checks")
    lock = json.loads(gzip.decompress(blob))
    blob = (HERE/"detail-pins.json.gz").read_bytes()
    require(sha(blob)==detail.PIN,"Unexpected grid information")
    info = json.loads(gzip.decompress(blob))
    return lock, info["cases"][SEGMENT+"-h1"], info["other"]


def target(start, grid, case, may_path, files):
    """Apply the same two public chart transforms as detail.py."""
    rc = np.indices((640,640)).reshape(2,-1).T+start
    knots = (rc+case["offset"])*detail.STEP
    uv = (knots+.5)*np.array(case["shape_other"])/case["shape_fine"]-.5
    xyz,_ = detail.chart_coordinates(uv,grid)
    pins = {"0/"+k[2:]:v for k,v in files.items()}
    y,used = detail.linear_ct((xyz-.5)/2,detail.LevelOne(may_path),pins,progress=0)
    require(set(used)==set(pins)-{"0/.zarray"},"Unexpected May blocks")
    return knots*20-.5,y.reshape(640,640)


def field(name, plan, maps, grid, case, may_path, files, archive_cache, visit=None):
    """Score one field at the original and the frozen perimeter-fit offsets."""
    entry = plan["sites"][name]
    start = entry["start"]
    require(entry["eligible"] and case["offset"]==plan["offsets"],"Unexpected registration")
    y,x = start
    native = maps["center"][y:y+640,x:x+640]
    require(native.shape==(640,640) and maps["valid"][y:y+640,x:x+640].all(),"Missing chart CT")
    pos,second = target(start,grid,case,may_path,files)
    old = archive_center.reference(SEGMENT)
    source = {"0/.zarray":old["header"],**{k:old["keys"][k] for k in entry["old"]}}
    lo = np.floor(pos.min(0)).astype(int)-10
    hi = np.ceil(pos.max(0)).astype(int)+11
    require(lo.tolist()==entry["lo"] and hi.tolist()==entry["hi"],"Source rectangle mismatch")
    image = detail.archive(archive_cache/old["prefix"],source,lo,hi)
    cubic = ndimage.map_coordinates(image,(pos-lo).T,order=3,mode="mirror").clip(0,255)
    data = {"fresh":native,"cubic":cubic.reshape(640,640)}
    recipe = dict(arch_prefix=old["prefix"],archive=source,origin=start,offset=case["offset"])
    sensitivity.controls(recipe,archive_cache,data)
    shift = detail.fit(data["cubic"],second)
    recipe["shift"] = shift
    results = dict(start=start,shift=list(shift),center_sha256=sha(native.tobytes()),
                   zero=detail.score(data,second,(0,0)),fitted=detail.score(data,second,shift))
    extra = sensitivity.stress(dict(**data,target=second),recipe)
    results["extra"] = {k:v for k,v in extra.items() if not k.startswith("fit_")}
    if visit is not None:
        visit(name,data,second,results)
    return results,detail.coefficients(native,detail.CENTER,detail.HIGH),detail.coefficients(
        second,detail.CENTER,detail.HIGH,shift)

def summary(records, names, mode):
    def group(key):
        return np.array([records[n][mode][key] for n in names],float)
    raw = group("fresh")
    cubic = group("cubic")
    best = np.maximum.reduce([group(k) for k in sensitivity.METHODS])
    return dict(n=len(names),fresh=float(raw.mean()),cubic=float(cubic.mean()),
                delta=float((raw-cubic).mean()),wins=int((raw>cubic).sum()),
                higher_positive=int(((raw>cubic)&(raw>0)).sum()),
                best_delta=float((raw-best).mean()),best_wins=int((raw>best).sum()))


def run(study, tiff, maps_path, cache, fetch=False, site=None, *, source_dirs=None, visit=None):
    lock,case,may = load()
    image = check_map(tiff,SEGMENT)
    rows = list(table(study.read_bytes(),image.shape))
    expected = {}
    for q in rows:
        number = q["number"]
        name = f"{number:02d}" + ("-alt"+str(q["alternative"]) if q["alternative"] else "")
        expected[name] = (np.array(q["fresh_yx"])-320).tolist()
    require(len(expected)==25 and expected=={k:v["start"] for k,v in lock["sites"].items()},
            "External positions changed")
    old = archive_center.reference(SEGMENT)
    archive_cache,may_cache,mesh_cache = source_dirs if source_dirs else (cache,cache,cache)
    bring(mesh_cache,"",case["grid"],fetch)
    grid = detail.grid((mesh_cache/next(iter(case["grid"]))).parent)
    maps = read_chart(maps_path,(0,0),reference(SEGMENT)["shape"],basic=True)
    require(maps["segment"]==SEGMENT and (maps_path/"complete.json").is_file(),
            "Use the complete 055 March maps")
    results,signals,targets = {},{},{}
    for name in sorted(expected):
        if site is not None and int(name[:2])!=site:
            continue
        entry = lock["sites"][name]
        files = {k:lock["may"][k] for k in ["1/.zarray",*entry["may"]]}
        source = {"0/.zarray":old["header"],**{k:old["keys"][k] for k in entry["old"]}}
        bring(archive_cache,old["prefix"],source,fetch)
        bring(may_cache,may,files,fetch)
        row,a,b = field(name,lock,maps,grid,case,may_cache/may,files,archive_cache,visit)
        results[name],signals[name],targets[name] = row,a,b
        q = row["fitted"]
        print(name,row["shift"],round(q["fresh"]-q["cubic"],5),flush=True)
    report = dict(positions=URL,inputs=LOCK,segment=SEGMENT,fields=results)
    if site is None:
        names = [name for name in results if "-alt" not in name]
        groups = {"all":names,"separated":lock["controls"]["spaced"]}
        report["summary"] = {
            label:{mode:summary(results,ids,mode) for mode in ("zero","fitted")}
            for label,ids in groups.items()}
        for name in names:
            y,x = expected[name]
            wrong = min(names,key=lambda n:(-((expected[n][0]-y)**2+(expected[n][1]-x)**2),n))
            results[name]["mismatch"] = dict(march=wrong,
                cosine=detail.cosine(signals[wrong],targets[name]))
    return report


def shifted(image, dy, dx):
    """Move a 640 field. The blank outer strip is outside every used pixel."""
    require(image.shape==(640,640) and max(abs(dy),abs(dx))<=2,"Unexpected translation")
    view = np.zeros_like(image)
    y0,x0 = max(0,-dy),max(0,-dx)
    y1,x1 = min(640,640-dy),min(640,640-dx)
    require(max(y0,x0)<=2 and min(y1,x1)>=638,"Insufficient margin")
    view[y0:y1,x0:x1] = image[y0+dy:y1+dy,x0+dx:x1+dx]
    return view


class Recenter:
    """Optional sensitivity test keeping the printed fraction until the fine grid."""
    def __init__(self, path, gallery=None):
        self.gallery = gallery
        self.direct = {}
        self.rows = {f'{r["number"]:02d}':r for r in table(
            path.read_bytes(),archive_center.reference(SEGMENT)["shape"][1:])
            if not r["alternative"]}
        # Fit uses the perimeter plus a search radius of four. No center or
        # fit pixel may use the two-row/two-column unobserved margins.
        require(all(6<=u<=570 for pair in detail.BORDER+detail.CENTER for u in pair),
                "Check the spatial masks before moving centers")

    def __call__(self,name,images,other,results):
        if self.gallery:
            self.gallery(name,images,other,results)
        if name not in self.rows:
            return
        row = self.rows[name]
        offset = (np.array(row["direct_fresh_yx"])-row["fresh_yx"]).tolist()
        raw = {k:shifted(v,*offset) for k,v in images.items()}
        target = shifted(other,*offset)
        move = detail.fit(raw["cubic"],target)
        score = dict(start=(np.array(results["start"])+offset).tolist(),
                     shift=list(move),offset=offset,
                     zero=detail.score(raw,target,(0,0)),fitted=detail.score(raw,target,move))
        self.direct[name] = score
        if self.gallery:
            self.gallery(name,raw,target,score,from_fraction=True)

    def report(self):
        result = dict(fields=self.direct,role="Post hoc direct fine snap, original 640 image support")
        if len(self.direct)==24:
            plan,_,_ = load()
            groups = {"all":sorted(self.direct),"separated":plan["controls"]["spaced"]}
            result["summary"] = {
                label:{mode:summary(self.direct,ids,mode) for mode in ("zero","fitted")}
                for label,ids in groups.items()}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path,help="Pinned shift.json")
    parser.add_argument("tiff",type=Path,help="Original full-resolution March prediction")
    parser.add_argument("maps",type=Path,help="Complete calibrated March 055 maps")
    parser.add_argument("--site",type=int,choices=range(1,25))
    parser.add_argument("--cache",type=Path,required=True,help="Directory above PHerc0814")
    parser.add_argument("--fetch",action="store_true",help="Download missing raw data")
    parser.add_argument("--output",type=Path,required=True,help="New JSON report")
    parser.add_argument("--view",type=Path,help="Also write a complete offline HTML comparison")
    parser.add_argument("--direct",type=Path,help="Also report direct fine-grid snapping separately")
    args = parser.parse_args()
    paths = [p for p in (args.output,args.view,args.direct) if p]
    if len(set(p.resolve() for p in paths))!=len(paths) or any(p.exists() for p in paths):
        parser.error("Use a different new path for each output")
    if args.view and args.site:
        parser.error("--view requires all sites and a separate new file")
    gallery = None
    if args.view:
        from site_gallery import Gallery
        gallery = Gallery(args.study)
    visitor = Recenter(args.study,gallery) if args.direct or gallery else None
    report = run(args.study,args.tiff,args.maps,args.cache,args.fetch,args.site,visit=visitor)
    if gallery:
        gallery.write(report,visitor.report(),args.view)
    if args.direct:
        raw = (json.dumps(visitor.report(),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        publish(args.direct,lambda f:f.write(raw))
    body = (json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    publish(args.output,lambda f:f.write(body))
    print(report.get("summary","Compared one site"))


if __name__=="__main__":
    main()
