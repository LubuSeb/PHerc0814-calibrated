"""Inspect a March chart location on the May scan. This never updates either surface."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from detail import grid, native
from location_inputs import INDEX, R2, database, prepare, sample
from location_score import propose, measurements, warnings_for
from oracle import chart_coordinates
from restore import verified_manifest, write_json
from stackcheck import require

UNITS = ("March global zero-based row,column on the 2.399 um chart. XYZ arrays are "
         "zero-based full-resolution voxel centers in each named scan. The shift "
         "applies to the May sampling grid, in March chart pixels, before interpolation.")


# These tags travel in both the NPZ and JSON so a detached patch is unambiguous.
SAMPLING = dict(chart_pitch_um=2.399, xyz_level=0, xyz_order="XYZ", pixel_order="YX",
                march_intensity_level=0, march_voxel_um=2.399,
                may_intensity_level=1, may_voxel_um=1.129, may_sample_um=2.258,
                may_level1_xyz="(may_level0_xyz + 0.5) / 2 - 0.5",
                august_voxel_um=9.362, august_intensity="absent")


def choose(index, site, at):
    if site:
        case = index["cases"][site]
        return case["id"],[c+320 for c in case["origin"]]
    seg,row,col = at
    if seg=="20260226123353":
        raise ValueError("This surface falls outside the May scan. Use the paired August view.")
    require(seg in index["charts"],"No paired scan for that chart. See --list.")
    return seg,[int(row),int(col)]


def crop(a,shift=(0,0)):
    y,x = shift
    return a[128+y:512+y,128+x:512+x].copy()


def view_data(index,seg,at,source,march,may,shift):
    coarse = verified_manifest()[seg]["meshes"]["coarse"]
    pair = grid(source["mesh"].parent/Path(coarse["key"]).name)
    require(tuple(pair.shape[:2])==tuple(index["charts"][seg]["shape_fine"]),"Wrong August grid")
    knots = crop(source["knots"].reshape(640,640,2))
    xyz,_ = chart_coordinates(knots.reshape(-1,2),pair)
    return dict(segment=seg,at_yx=np.array(at),origin_yx=np.asarray(at)-192,shift_yx=np.array(shift),
                march=crop(march),may_zero=crop(may),may_shifted=crop(may,shift),
                march_xyz=crop(source["march"].reshape(640,640,3)),
                august_xyz=xyz.reshape(384,384,3),
                may_zero_xyz=crop(source["may"].reshape(640,640,3)),
                may_shifted_xyz=crop(source["may"].reshape(640,640,3),shift))


def reference_matches(index,site,scores,r2):
    if site is None:
        return
    from location_benchmark import compare,reference
    ref = reference()
    rows = (ref["supplementary"] if r2 else ref["scores"])[site]
    for k,out in scores.items():
        name = "deform_"+k if r2 else k
        if name in rows:
            compare(out,rows[name])


def evaluate(index,site,seg,at,source,march,may,pins,args,work):
    model = "direct"
    reference = march
    if args.renderer is not None:
        model = "fresh"
        case = index["cases"][site]
        reference = native(args.renderer,args.cache/index["scan"],source["mesh"],case,work)
        require(np.max(np.abs(march-reference))<=1,"Native samples differ from direct CT")
    fits = propose({model:reference},may)
    scores = measurements(march,may,fits)
    key = f"outer_{model}_balanced"
    low = f"outer_{model}_low"
    selected = fits[key]
    shift = selected["shift"]
    reference_matches(index,site,scores,args.r2)
    snap = view_data(index,seg,at,source,march,may,shift)
    alerts = warnings_for(selected,scores["zero"],scores[key])
    if fits[low]["shift"]!=shift:
        alerts.append("The broad-feature fit prefers a different shift.")
    if any(v.min()<=1e-10 or v.max()>=255-1e-10 for v in (march,may)):
        alerts.append("Some values reach 0 or 255. Check for masked or clipped material.")
    metrics = dict(zero=scores["zero"],shifted=scores[key],low_only=scores[low])
    info = dict(segment=seg,site=site,at_yx=at,units=UNITS,sampling=SAMPLING,shape_yx=[384,384],
                origin_yx=snap["origin_yx"].tolist(),center_yx=[192,192],
                scans=dict(march=index["scan"],may=index["other"],august="20250804134230"),
                starting_geometry="r2" if args.r2 else "paired",registration_sha256=R2 if args.r2 else None,
                rule=key,perimeter=selected,low_perimeter=fits[low],center=metrics,warnings=alerts,
                result="Candidate only. Verify against anatomy. No sheet or ink label.",
                center_xyz={k:v[192,192].tolist() for k,v in snap.items() if k.endswith("_xyz")})
    write_json(work/"inputs.json",dict(index_sha256=INDEX,march=source["fine"],may=pins))
    write_json(work/"location.json",info)
    if not args.no_html:
        from location_view import write
        write(work/"Inspect.html",snap,info)
    with (work/"pair.npz").open("xb") as f:
        np.savez_compressed(f,**snap,**SAMPLING,units=UNITS,starting_geometry=info["starting_geometry"],
                            march_scan="20260309142202",august_scan="20250804134230",may_scan="20260521123630")
    return info


def run(args,index):
    seg,at = choose(index,args.site,args.at)
    require(args.renderer is None or args.site,"Use --renderer with a fixed --site")
    dest = args.output.resolve()
    cache = args.cache.resolve()
    require(not args.output.is_symlink() and not dest.exists(),"Use a new output directory")
    require(not dest.is_relative_to(cache) and not cache.is_relative_to(dest),
            "Use separate input and output directories")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)/"candidate"
        work.mkdir()
        src = prepare(index,seg,at,cache,work,args.fetch,args.r2)
        keys = [k for k in src["fine"] if k.startswith("0/") and k!="0/.zarray"]
        n = len(keys)+len(src["high"])
        extra = sorted(set(src["high"])-set(index["sha256"]))
        print(seg,"March chart",at,"CT blocks",len(keys),"+",len(src["high"]),
              f"({2*n} MiB total, excluding headers and meshes)",flush=True)
        if extra:
            print(len(extra),"May blocks use single-part S3 object checksums on first read.")
        if args.plan:
            write_json(work/"plan.json",dict(segment=seg,at_yx=at,march=keys,may=src["high"],
                                             index_sha256=INDEX,r2=args.r2,s3_only=extra))
        else:
            a,b,pins = sample(index,src,cache,args.fetch)
            result = evaluate(index,args.site,seg,at,src,a,b,pins,args,work)
            for name in ("zero","shifted"):
                r = result["center"][name]
                print(name,r["shift"],*(f"{key} {r[key]:.5f}" for key in ("high","middle","low")))
            print(result["result"])
            for warning in result["warnings"]:
                print(warning)
        require(not dest.exists(),"Output already exists")
        work.rename(dest)


def main():
    index = database()
    parser = argparse.ArgumentParser(description=__doc__)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--list",action="store_true",help="Show paired charts and fixed test sites")
    query.add_argument("--site",choices=sorted(index["cases"]))
    query.add_argument("--at",nargs=3,metavar=("SEGMENT","ROW","COLUMN"),help="Global March fine chart pixel")
    parser.add_argument("--cache",type=Path,default=Path("inputs"))
    parser.add_argument("--output",type=Path,help="New directory, separate from the cache")
    parser.add_argument("--fetch",action="store_true",help="Fetch missing public objects")
    parser.add_argument("--plan",action="store_true",help="Plan from the small grids without reading CT")
    parser.add_argument("--r2",action="store_true",help="Use ericnyt's volreg 1.3.0 inverse as the starting geometry")
    parser.add_argument("--renderer",type=Path,help="Use a native March perimeter on a fixed site")
    parser.add_argument("--no-html",action="store_true")
    args = parser.parse_args()
    if args.list:
        for name in index["cases"]:
            seg,at = choose(index,name,None)
            print("--site",name,"   --at",seg,*at)
        return
    if args.output is None:
        parser.error("--output is required")
    try:
        run(args,index)
    except (ValueError,FileNotFoundError) as e:
        parser.error(str(e))


if __name__=="__main__":
    main()
