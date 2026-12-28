"""Check both geometric conventions used to compare March and May CT.

Rebuild all five May grids from the March meshes and the inverse R1 affine.
Check one raw CT block near each of the 15 field centers against level one.
Neither check measures alignment to the physical sheet.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from detail import PIN, STEP, grid
from oracle import chart_coordinates
from preview import bring, pinned
from restore import sha, verified_manifest, write_json
from stackcheck import require

GRID = "97a6b80b72ec8c76816d3dc6579d28226868f9c35a823f9a72241bd72954931e"


def valid(a):
    return np.isfinite(a).all(-1) & (a!=-1).all(-1)


def regrid(first, second, inverse, shifted=True):
    # Replay the float32 half-pixel resize used by the original geometry tool.
    x = first.copy()
    keep = valid(x)
    x[keep] = (x[keep].astype(float) @ inverse[:3,:3].T + inverse[:3,3]).astype("f")
    phase = .5 if shifted else 0.
    axes = [np.clip((np.arange(b,dtype="f")+phase)*np.float32(a/b)-phase,0,a-1)
            for a,b in zip(first.shape[:2],second.shape[:2])]
    r,c = (np.floor(z).astype(int) for z in axes)
    u = (axes[1]-c).astype("f")[None,:,None]
    v = (axes[0]-r).astype("f")[:,None,None]
    tl,tr,bl,br = (x[i[:,None],j] for i in (r,np.minimum(r+1,len(x)-1))
                   for j in (c,np.minimum(c+1,x.shape[1]-1)))
    ok = valid(tl)&valid(tr)&valid(bl)&valid(br)
    live = valid(second)
    pred = (tl*(1-u)+tr*u)*(1-v)+(bl*(1-u)+br*u)*v
    distance = np.linalg.norm((pred[ok&live].astype(float)-second[ok&live])*1.129,axis=1)
    return dict(compared=int(distance.size), support_mismatch=int((ok!=live).sum()),
                median_um=float(np.median(distance)), max_um=float(distance.max()))


def blocks(site, case, grid2, cache, study, pin, fetch):
    n,m = np.array(case["shape_fine"]),np.array(case["shape_other"])
    rc = (np.array(case["origin"])+319.5+case["offset"])*STEP
    xyz,_ = chart_coordinates((rc[None]+.5)*m/n-.5,grid2)
    loc = np.floor(xyz[0,::-1]/128).astype(int)
    key = lambda a: "/".join(map(str,a))
    l0,l1 = "0/"+key(loc),"1/"+key(loc//2)
    require(pin["sites"][site]==l0 and pin["raw"][l1]==case["high"][l1],
            "Unexpected raw CT position")
    bring(cache,study["other"],{k:pin["raw"][k] for k in (l0,l1)},fetch)
    def read(k):
        return np.fromfile(cache/study["other"]/k,dtype="u1").reshape(128,128,128)
    high = read(l0)
    corner = 64*(loc%2)
    low = read(l1)[tuple(slice(i,i+64) for i in corner)]
    average = high.reshape(64,2,64,2,64,2).mean((1,3,5))
    # A L1 value is the average at even and odd indexes in all three axes,
    # rounded to nearest, ties to even. Its L0 center is therefore 2*i+0.5.
    require(np.array_equal(np.rint(average),low), "Unexpected level-one reduction")
    difference = np.count_nonzero(low!=high[::2,::2,::2])
    require(difference>0, "Inconclusive even-index control")
    return dict(raw=l0, reduced=l1, matches=int(low.size), even_index_different=int(difference))


def verify(cache, fetch):
    pin = pinned("grid-pins.json",GRID)
    source = Path(__file__).with_name("detail-pins.json.gz").read_bytes()
    require(pin["plan"]==sha(source)==PIN,"Changed paired study")
    study = json.loads(gzip.decompress(source))
    bring(cache,"",pin["transform"],fetch)
    transform = json.loads((cache/next(iter(pin["transform"]))).read_bytes())
    matrix = np.array(transform["transformation_matrix"])
    inverse = np.linalg.inv(np.vstack((matrix,[0,0,0,1])))
    bring(cache,study["other"],pin["headers"],fetch)
    meshes = verified_manifest()
    pairs = {}
    checks = {}
    for site,case in sorted(study["cases"].items()):
        seg = case["id"]
        first = meshes[seg]["meshes"]["fine"]
        bring(cache,first["key"]+"/",first["sha256"],fetch)
        bring(cache,"",case["grid"],fetch)
        a = grid(cache/first["key"])
        b = grid((cache/next(iter(case["grid"]))).parent)
        require(list(a.shape[:2])==case["shape_fine"] and list(b.shape[:2])==case["shape_other"],
                "Unexpected grid shape")
        if seg not in pairs:
            ok = regrid(a,b,inverse)
            require(ok["support_mismatch"]==0 and ok["max_um"]<.01,"Unexpected transformed geometry")
            pairs[seg] = dict(replay=ok, no_half_pixel=regrid(a,b,inverse,False))
        checks[site] = blocks(site,case,b,cache,study,pin,fetch)
    count = sum(x["replay"]["compared"] for x in pairs.values())
    samples = sum(x["matches"] for x in checks.values())
    require(len(pairs)==5 and count==276651 and samples==3932160 and len(checks)==15,"Incomplete test")
    return dict(registration=PIN,source=GRID,grids=pairs,blocks=checks,knots=count,samples=samples,
                convention="(xyz - 0.5) / 2 for the center of the eight contributing raw CT voxels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true",help="Fetch about 60 MiB plus supporting geometry")
    parser.add_argument("--output",type=Path,required=True,help="New JSON report")
    args = parser.parse_args()
    require(not args.output.exists(),"Use a new report")
    report = verify(args.cache,args.fetch)
    write_json(args.output,report)
    print("Replayed",report["knots"],"live knots and",report["samples"],"level-one values")


if __name__=="__main__":
    main()
