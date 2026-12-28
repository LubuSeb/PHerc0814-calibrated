"""Reproduce the nine fixed local-placement comparisons. No checkpoint is required."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage

from detail import archive, native
from location_inputs import R2, database, prepare, sample
from location_score import BANDS, measurements, propose
from oracle import linear_ct
from preview import bring, pinned
from restore import write_json
from sensitivity import controls
from stackcheck import require

REFERENCE = "858cbcfc5699c6ae19703423270cf7dc57fb90c70178def34abbdc449c634f26"


def reference():
    return pinned("evidence/locations.json",REFERENCE)


def compare(observed, expected):
    require(observed["shift"]==expected["shift"],"Frozen placement differs")
    for band in BANDS:
        require(abs(observed[band]-expected[band])<1e-8, f"Different {band} agreement")


def original(index,case,src,march,choices,args):
    """Use the unaveraged May scan on the center plus the fixed four-pixel search halo."""
    xyz = src["may"].reshape(640,640,3)[124:516,124:516].reshape(-1,3)
    pins = {"0/.zarray":index["sha256"]["0/.zarray"], **case["raw"]}
    bring(args.cache,index["other"],pins,args.fetch)
    values,used = linear_ct(xyz,args.cache/index["other"],pins,progress=0)
    require(set(used)==set(case["raw"]),"Unexpected level-zero footprint")
    target = np.full((640,640),np.nan)
    target[124:516,124:516] = values.reshape(392,392)
    return measurements(march,target,choices)


def single(index,ref,site,work,args):
    case = index["cases"][site]
    ident = case["id"]
    at = [k+320 for k in case["origin"]]
    record = {**index["charts"][ident],**case}
    work.mkdir()
    src = prepare(index,ident,at,args.cache,work,args.fetch,args.r2)
    a,b,pins = sample(index,src,args.cache,args.fetch)
    require(all(index["sha256"].get(k)==v for k,v in pins.items()),"Incomplete fixed-site reference")
    group = {"direct":a}
    if args.renderer is not None:
        group["fresh"] = native(args.renderer,args.cache/index["scan"],src["mesh"],case,work)
        require(abs(group["fresh"]-a).max()<=1,"Native March differs from direct CT")

    bring(args.cache,case["arch_prefix"],case["archive"],args.fetch)
    old = src["knots"]*20-.5
    start,stop = np.floor(old.min(0)).astype(int)-10,np.ceil(old.max(0)).astype(int)+11
    data = archive(args.cache/case["arch_prefix"],case["archive"],start,stop)
    cubic = ndimage.map_coordinates(data,(old-start).T,order=3,mode="mirror")
    group["cubic"] = cubic.clip(0,255).reshape(640,640)
    if not args.r2:
        controls(record,args.cache,group)
    predictions = propose(group,b,controls=not args.r2)
    if args.r2:
        # Only the supplementary R2 rules that were run and recorded.
        predictions = {k:v for k,v in predictions.items() if k.endswith("_balanced") or k=="outer_cubic_low"}
    scores = measurements(a,b,predictions)
    for k,item in scores.items():
        check = ref["supplementary"][site]["deform_"+k] if args.r2 else ref["scores"][site][k]
        compare(item,check)
    result = dict(site=site,segment=ident,at_yx=at,scores=scores)
    if args.original:
        raw = original(index,case,src,a,predictions,args)
        for k,item in raw.items():
            compare(item,ref["raw"][site][k])
        result["raw"] = raw
    match = "outer_fresh_balanced" if args.renderer is not None else "outer_direct_balanced"
    r = scores[match]
    print(site,len(scores),"placements",r["shift"],*(f"{k} {r[k]:.6f}" for k in BANDS),flush=True)
    return result


def summarize(rows,field):
    result = {}
    for key in rows[0][field]:
        vals = [row[field][key] for row in rows]
        result[key] = {band:float(np.mean([r[band] for r in vals])) for band in BANDS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    index = database()
    parser.add_argument("site",choices=["all",*sorted(index["cases"])])
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="New JSON file")
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--renderer",type=Path,help="Include native March perimeter")
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--original",action="store_true",help="Also measure the fixed shifts at May L0")
    extra.add_argument("--r2",action="store_true",help="Run the independent public warp comparison")
    args = parser.parse_args()
    require(not args.output.exists(),"Use a new report name")
    sites = sorted(index["cases"]) if args.site=="all" else [args.site]
    ref = reference()
    rows = []
    for site in sites:
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(single(index,ref,site,Path(tmp)/"case",args))
    out = dict(reference=REFERENCE,primary_protocol=ref["plan"],r2=R2 if args.r2 else None,
               native=args.renderer is not None,rows=rows,means=summarize(rows,"scores"))
    if args.original:
        out["may_l0"] = summarize(rows,"raw")
    write_json(args.output,out)
    for k in ("zero","outer_cubic_low","outer_cubic_balanced","outer_direct_balanced","outer_fresh_balanced"):
        if k in out["means"]:
            print(k,out["means"][k])


if __name__=="__main__":
    main()
