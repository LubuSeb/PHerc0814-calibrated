"""Reproduce the offline CT download index from verified XYZ grids.

Only for the pinned, unrotated linear Villa renders. Does not read CT values.
The plan unions the source boxes swept out by the individual surface normals,
including the neighbors needed for trilinear interpolation.
"""
import argparse
import gzip
import json
from pathlib import Path

from check_order import pins, positions
from coordinates import grid_at
from patch_numpy import geometry, plan
from render import HERE, PITCH, expected_blocks, specification
from restore import verified_manifest
from stackcheck import require, sha

INDEX = "52bcaaa2e38857832f90f33ff5b1fc3fa3f382f437e1a8b948446154dcd978e2"
FILE = "patch-inputs.json.gz"


def build_segment(restored, segment, mode):
    kind, spec, _, _, signature = specification(segment,mode)
    grid = grid_at(restored, segment, kind)
    dims, digests = pins(segment,mode)
    shape = spec["canvas"]
    require(dims[1:]==shape,"Reference size changed")
    codes = {key:i for i,key in enumerate(spec["chunks"])}
    tiles, zeros = [], {}
    for (r,c),digest in zip(positions(dims),digests,strict=True):
        geom = geometry(grid,PITCH[kind],shape,(r,c))
        count = int(geom[3].sum())
        length = dims[0]*geom[3].size
        if length not in zeros:
            zeros[length] = sha(bytes(length))
        require(bool(count)==(digest!=zeros[length]),"Support and tile disagree")
        keys = ["0/%d/%d/%d" % k for k in plan(geom,dims[0])]
        require(all(k in codes for k in keys),"CT bound escapes the checked source inventory")
        tiles.append([count,*sorted(codes[k] for k in keys)])
    ref = expected_blocks(segment,mode)
    require(sum(v[0] for v in tiles)==ref["centers"] and
            sum(bool(v[0]) for v in tiles)==ref["blocks"],"Support and mesh disagree")
    return dict(manifest=signature, shape=shape, tiles=tiles)


def read():
    data = (HERE / FILE).read_bytes()
    require(sha(data)==INDEX,"Changed CT download index")
    return json.loads(gzip.decompress(data))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("restored", type=Path, help="Parent of the calibrated pairs")
    arg.add_argument("--segment", choices=sorted(verified_manifest()))
    args = arg.parse_args()
    table = read()
    for sid in ([args.segment] if args.segment else sorted(verified_manifest())):
        for mode in ("fine","coarse28","coarse"):
            part = build_segment(args.restored,sid,mode)
            require(part==table[sid][mode], f"Chunk index mismatch for {sid} {mode}")
            print(sid,mode,len(part["tiles"]),"tiles verified",flush=True)
