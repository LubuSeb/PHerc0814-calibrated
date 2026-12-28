"""Compare registered March 109-plane traces with the published, coarser stacks.

This compares two index orders at fixed XY. It does not choose a physical
sheet face. Use check_order.py to diagnose a partial reversal after a retry.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_order import block, layout, pins, require, sha
from render import cache_file

PLAN = "6f683b4cfed8442b607ed5dae3b2207382d290a8f7122d46cbc393a74ec3f912"


def plan():
    data = Path(__file__).with_name("depth-positions.json").read_bytes()
    require(sha(data) == PLAN, "Wrong depth-comparison plan")
    return json.loads(data)["records"]


def read_square(shape, origin, size, read):
    y0, x0 = origin
    h, w = size
    require(len(shape) == 3 and shape[0] == 109 and 0 <= y0 < y0+h <= shape[1]
            and 0 <= x0 < x0+w <= shape[2], "Invalid crop dimensions")
    result = np.empty((109, h, w), np.uint8)
    for y in range(y0//128*128, y0+h, 128):
        for x in range(x0//128*128, x0+w, 128):
            a = read(y, x)
            top, bottom = max(y0, y), min(y0+h, y+128)
            left, right = max(x0, x), min(x0+w, x+128)
            result[:, top-y0:bottom-y0, left-x0:right-x0] = a[:, top-y:bottom-y, left-x:right-x]
    return result


def historical(site, cache, fetch):
    root = cache/site["prefix"]

    def get(key):
        expected = site["sha256"][key]
        if fetch:
            cache_file(root, key, expected, site["prefix"])
        body = (root/key).read_bytes()
        require(sha(body) == expected, f"Archived data differ at {key}")
        return body

    def read(y, x):
        key = f"0/0/{y//128}/{x//128}"
        return np.frombuffer(get(key), np.uint8).reshape(109,128,128)

    dims = json.loads(get("0/.zarray"))["shape"]
    lower, upper = np.asarray(site["old_ranges"]).T
    return read_square(dims, lower, upper-lower, read)


def recalibrated(site, stack, mode):
    shape, codes = pins(site["id"], mode)
    require(shape == layout(stack), "Incorrect render geometry")
    width = (shape[2]+127)//128

    def read(y, x):
        a, _ = block(stack, shape, y, x)
        require(sha(a.tobytes()) == codes[(y//128)*width + x//128], "Unexpected tile contents")
        return a

    s = site["size"]
    offset = site["origin"] if mode == "fine" else [0, 0]
    return read_square(shape, offset, [s,s], read)


def align(site, old, fresh):
    """Use a fixed linear sampler in XY. Keep only fully supported traces."""
    require(fresh.shape == (109, site["size"], site["size"]), "Incorrect calibrated patch")
    lo, hi = np.asarray(site["old_ranges"]).T
    require(old.shape == (109, *(hi-lo)), "Incorrect archive patch")
    p = np.indices(old.shape[1:]).reshape(2,-1).T
    local = ((p + lo + .5)/(20*site["step"]) - site["offset"] - site["origin"])
    index = np.floor(local).astype(int)
    require(index.min() >= 0 and index.max() < site["size"]-1, "Missing input neighbors")
    frac = local-index
    mask = old.any(axis=0).ravel()
    result = np.zeros((109,len(index)), np.float64)
    for dr in (0,1):
        for dc in (0,1):
            values = fresh[:,index[:,0]+dr,index[:,1]+dc]
            weight = np.where([dr,dc], frac, 1-frac).prod(axis=1)
            mask &= values.any(axis=0)
            result += values * weight
    require(mask.any(), "No live traces in common")
    return old.reshape(109,-1)[:,mask].astype(float), result[:,mask]


def correlation(x, y):
    if not (np.ptp(x) and np.ptp(y)):
        return None
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])


def diagnostic(old, fresh, slab):
    original = old[slab]
    x = fresh[slab]
    reverse = old[::-1][slab]
    d = x - x.mean(axis=0)
    out = {}
    for key, candidate in (("as_stored", original), ("reversed", reverse)):
        out[key] = dict(correlation=correlation(x, candidate),
                        centered=correlation(d, candidate-candidate.mean(axis=0)),
                        mae=float(np.abs(candidate-x).mean()))
    diff = np.abs(original-x).sum(0)-np.abs(reverse-x).sum(0)
    out["closer_by_trace"] = dict(stored=int((diff<0).sum()), reverse=int((diff>0).sum()),
                                  tied=int((diff==0).sum()))
    return out


def measure(site, old, fresh):
    a, b = align(site, old, fresh)
    return dict(traces=a.shape[1], excluded=old.shape[1]*old.shape[2]-a.shape[1],
                archived=sha(old.tobytes()), calibrated=sha(fresh.tobytes()),
                all_planes=diagnostic(a,b,slice(None)), model_planes=diagnostic(a,b,slice(23,85)))


def main():
    records = plan()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=sorted(records))
    parser.add_argument("--stack", required=True, type=Path, help="Verified fine or example stack.zarr")
    parser.add_argument("--cache", required=True, type=Path, help="Root containing PHerc0814")
    parser.add_argument("--fetch", action="store_true", help="Download missing archived 109-plane blocks")
    parser.add_argument("--output", type=Path, help="New JSON report")
    args = parser.parse_args()
    site = records[args.site]
    mode = "example" if args.site.endswith("-example") else "fine"
    fresh = recalibrated(site, args.stack, mode)
    result = measure(site, historical(site,args.cache,args.fetch), fresh)
    data = json.dumps({args.site:result},indent=2,allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(data+"\n")
    print(data)


if __name__ == "__main__":
    main()
