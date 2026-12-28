"""Read the center of the original March stack. Keep empty columns distinct.

Archive files are sparse Zarr v2 blocks from a fixed public snapshot. The
optional small NPZ stores decoded plane 54 and whole-column support. It is
checked against the same table as the original 109-plane archive.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from render import cache_file
from restore import verified_manifest
from windows import publish, require, sha

INDEX = "9eabb0c80f5010ff3d805a39c38cf4b14e95c3c06ab0cfdf7bb0f2e77b08d68b"


def reference(segment):
    table = Path(__file__).with_name("archive-centers.json.gz").read_bytes()
    require(sha(table)==INDEX and segment in verified_manifest(), "Unknown archive reference")
    return json.loads(gzip.decompress(table))[segment]


def checked(segment, plane, support):
    ref = reference(segment)
    require(plane.dtype==support.dtype==np.uint8 and list(plane.shape)==ref["shape"][1:]
            and support.shape==plane.shape and sha(plane.tobytes())==ref["plane"]
            and sha(support.tobytes())==ref["bits"] and ref["complete"]==ref["occupied"]
            and np.all((support==0)|(support==3)) and not plane[support==0].any(),
            "Archive or mask differs from the reference")
    return plane, support


def load(path, segment):
    with np.load(path,allow_pickle=False) as t:
        require(set(t.files)=={"segment","plane","support"} and t["segment"].item()==segment,
                "Expected the original March stack for this segment")
        return checked(segment,t["plane"],t["support"])


def original(cache, segment, fetch=False):
    ref = reference(segment)
    root = Path(cache)/ref["prefix"]
    def data(key, expected):
        if fetch:
            cache_file(root,key,expected,ref["prefix"])
        body = (root/key).read_bytes()
        require(sha(body)==expected, f"Wrong archive block {key}")
        return body
    desc = json.loads(data("0/.zarray",ref["header"]))
    require(desc==dict(zarr_format=2,shape=ref["shape"],chunks=[109,128,128],
                       dtype="|u1",compressor=None,fill_value=0,order="C",filters=None,
                       dimension_separator="/"), "Unexpected archive layout")
    _,h,w = ref["shape"]
    plane = np.zeros((h,w),np.uint8)
    support = np.zeros_like(plane)
    for key, pin in sorted(ref["keys"].items()):
        z = np.frombuffer(data(key,pin),np.uint8).reshape((109,128,128))
        y,x = (int(t)*128 for t in key.split("/")[-2:])
        to = np.s_[y:y+128,x:x+128]
        a = z[:,:min(128,h-y),:min(128,w-x)]
        plane[to] = a[54]
        # Bit 0 for [23,85). Bit 1 for the entire stack.
        support[to] = a[23:85].any(axis=0).astype(np.uint8) | (a.any(axis=0).astype(np.uint8)<<1)
    return checked(segment,plane,support)


def save(segment, cache, out, fetch=False):
    plane,support = original(cache,segment,fetch)
    require(not out.exists(), "Use a fresh output filename")
    out.parent.mkdir(parents=True,exist_ok=True)
    publish(out, lambda f: np.savez_compressed(f,segment=segment,plane=plane,support=support))
    load(out,segment)
    print(segment,plane.shape,int(np.count_nonzero(support)), "occupied columns")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("segment",choices=sorted(verified_manifest()))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--fetch",action="store_true",help="Fetch missing inputs from the published archive")
    p.add_argument("--output",type=Path,required=True,help="A new .npz file")
    a = p.parse_args()
    save(a.segment,a.cache,a.output,a.fetch)
