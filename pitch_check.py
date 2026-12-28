"""Cross-check a shared nominal grid against a per-file fit.

Independent implementation of the geometric comparison described in
https://tifxyz-pitch-repair.craftbukkit.chatgpt.site/README.md (Haifeng Cheng).
Use the restored coordinate pairs. No data downloads or repair writes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coordinates import grid_at
from restore import GRID_MICRONS, PITCH, verified_manifest
from windows import publish, require


def parts(present):
    """Split disjoint 5 by 5 blocks of vertices and omit cells crossing blocks."""
    expanded = np.lib.stride_tricks.sliding_window_view(present,(2,2))
    r,c = np.where(expanded.all(axis=(2,3)))
    stay = ((r+1)//5==r//5) & ((c+1)//5==c//5)
    check = (r//5+2*(c//5))%3==0
    return (r[stay&~check],c[stay&~check]),(r[stay&check],c[stay&check])


def length(a):
    return np.sqrt(np.sum(np.square(a),axis=-1))


def corners(grid, where):
    y,x = where
    return grid[y,x],grid[y,x+1],grid[y+1,x],grid[y+1,x+1]


def fit(grid, select):
    a,b,c,d = corners(grid,select)
    rates = [np.median(length(delta*.5)) for delta in (c+d-a-b,b+d-a-c)]
    return float(1/np.sqrt(rates[0]*rates[1]))


def raster(shape, scale, check):
    # Match the float32 step and the centered raster in the renderer.
    s = float(np.float32(scale))
    n = np.asarray(shape,float)
    size = np.floor(n/s+.5).astype(int)
    off = (n*.5/s).astype("f").astype(float)-(size-1)/2
    centers = np.asarray(check).T+.5
    return size.tolist(),centers/s-off


def summary(error):
    med,p90 = np.percentile(error,[50,90])
    return dict(median=float(med),p90=float(p90),maximum=float(error.max()),
                above_4_pct=float(100*np.mean(error>4)))


def compare(grid, scale, groups, training, check):
    a,b,c,d = corners(grid,check)
    lengths = np.hstack((length(d-a),length(b-c)))/np.sqrt(2)
    area = (length(np.cross(b-a,c-a))+length(np.cross(b-d,c-d)))*.5
    result = {"held_cells":len(a),"fit_cells":len(training[0])}
    index = {}
    for key,pitch in (("fixed",scale),("fit",fit(grid,training))):
        errors = 100*abs(lengths*pitch-1)
        size,index[key] = raster(grid.shape[:2],pitch,check)
        ratio = float(np.median(area)*pitch*pitch)
        result[key] = dict(scale=pitch,shape_yx=size,area=ratio,**summary(errors))
        groups[key].append(errors)
    result["index_shift"] = summary(length(index["fixed"]-index["fit"]))
    result["index_shift"].pop("above_4_pct")
    return result


def compare_pairs(restored):
    tag = {"fine":"March","coarse":"T2"}
    groups = {name:{"fixed":[],"fit":[]} for name in tag.values()}
    cases = {}
    for sid in sorted(verified_manifest()):
        grids = {k:grid_at(restored,sid,k).astype(float) for k in tag}
        masks = [(grid>=0).all(axis=2) for grid in grids.values()]
        require(np.array_equal(*masks),"Different valid vertex locations")
        split = parts(masks[0])
        cases[sid] = {tag[k]:compare(grid,PITCH[k]/GRID_MICRONS,groups[tag[k]],*split)
                      for k,grid in grids.items()}
        old = (np.array(masks[0].shape)*20).tolist()
        require(cases[sid]["T2"]["fixed"]["shape_yx"]==old,"Unexpected shared grid")
    pooled = {key:{mode:summary(np.concatenate(errors)) for mode,errors in data.items()}
              for key,data in groups.items()}
    return dict(cases=cases,pooled=pooled,nominal_um=GRID_MICRONS,
                diagonal_statistic="absolute error in percent",
                index_shift="Euclidean distance in canvas indices at identical cell centers",
                held_cells_per_scan=sum(q["March"]["held_cells"] for q in cases.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path,help="New JSON report")
    args = parser.parse_args()
    report = compare_pairs(args.restored)
    raw = (json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    publish(args.output,lambda f:f.write(raw))
    print(report["held_cells_per_scan"],"check cells per scan")
    print(report["pooled"])


if __name__=="__main__":
    main()
