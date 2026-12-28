"""Verify the stored March depth profiles along the six scanner intersections.

Supply the six original March ZIPs and a cache of public historical surface
tiles. The offline viewer uses the packaged profiles. This command checks
them independently of the HTML. No network access without --fetch.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage

import archive_center
import depth_guard
import historical_depth
import read_stack
from windows import require, sha


HERE = Path(__file__).resolve().parent
SAVED = HERE / "evidence" / "line-depths.npz"
PINS = "a67894f94923d606f2afc49841e1c1a4b4da133a081191c935f881039b2a1f26"


def historical(sid, r, cache, fetch):
    old = archive_center.reference(sid)
    assert_keys = {k:old["keys"][k] for k in r["old_files"]}
    require(assert_keys == r["old_files"], "Historical input changed")
    site = dict(prefix=old["prefix"], sha256={"0/.zarray":old["header"], **assert_keys},
                old_ranges=list(zip(r["old_start"],r["old_stop"])))
    return historical_depth.historical(site,cache,fetch)


def limits(path, sid, start):
    """Use only the verified March XYZ mesh in the depth bundle."""
    with tempfile.TemporaryDirectory() as tmp, read_stack.source(path) as (names, loader):
        _, get = read_stack.identities(names, loader)
        src = read_stack.verified_manifest()[sid]["meshes"]["fine"]
        label = Path(src["key"]).name
        p = Path(tmp)/sid/label
        p.mkdir(parents=True)
        for k in ("meta.json","x.tif","y.tif","z.tif"):
            (p/k).write_bytes(get(f"restored/{sid}/{label}/{k}"))
        return depth_guard.evaluate(Path(tmp),sid,"fine",start,[384,384])


def registered(marks, r):
    xy = np.floor(np.asarray(marks[1])+.5).astype(int)
    require(xy.ndim == 2 and xy.shape[1] == 2 and len(xy) > 100 and
            np.all((0 <= xy) & (xy < 384)), "Invalid line extent")
    return xy[:,::-1] + np.asarray(r["start"])


def extract(sid, r, data, marks, depth, cache, fetch):
    path = depth / f"PHerc0814-{sid}-depth109.zip"
    current = read_stack.crop(path,r["start"],[384,384])
    require(current["segment"] == sid and current["mode"] == "fine" and
            np.array_equal(data["native"],current["depth_zyx"][54]),
            "Wrong surface, depth or registration")
    guard = limits(path,sid,r["start"])
    old = historical(sid,r,cache,fetch)
    require(old.shape == (109,*data["local"].shape) and old.any(0).all() and
            np.array_equal(old[54],data["local"]), "Unexpected historical patch")
    yx = registered(marks,r)
    y,x = (yx - r["start"]).T
    require(guard["projected"][y,x].all() and current["support"][y,x].all(),
            "Profile lacks a supported coordinate")
    coords = data["uv"][y*384+x]*20-.5-r["old_start"]
    close = np.floor(coords+.5).astype(int)
    old_values = old[:,close[:,0],close[:,1]].T
    cubic = np.empty((len(x),109),"u1")
    for z,plane in enumerate(old):
        a = plane.astype(float)+.5*(plane>0)
        cubic[:,z] = np.rint(ndimage.map_coordinates(a,coords.T,order=3).clip(0,255))
    fresh = current["depth_zyx"][:,y,x].T
    bounds = np.column_stack([guard[k][y,x] for k in ("first_plane","last_plane")])
    require(np.array_equal(cubic[:,54], data["archive"][y,x]), "Wrong historical registration")
    return dict(yx=yx.astype("<i4"), previous=(close+r["old_start"]).astype("<i4"),
                nearest=old_values, cubic=cubic, fresh=fresh, bounds=bounds.astype("<i2"))


def recreate(depth, cache, fetch):
    import six_views as sv
    ref = sv.read_reference()
    arrays = {}
    file = HERE/"evidence"/"six-views.npz"
    require(sv.file_hash(file)==sv.SAMPLES, "Wrong center samples")
    with np.load(file,allow_pickle=False) as t:
        for sid,r in ref.items():
            data = sv.inputs(sid,r,t)
            fields = extract(sid,r,data,sv.display_points(data["markers"]),depth,cache,fetch)
            arrays.update({sid+"_"+name:a for name,a in fields.items()})
            print(sid, len(fields["yx"]), "linked positions,", len(np.unique(fields["yx"],axis=0)),
                  "distinct pixels,", int(np.sum(np.any(fields["bounds"] != [0,108],axis=1))),
                  "positions with a depth warning", flush=True)
    return arrays


def check(arrays):
    require(len(arrays)==36, "Incomplete profile set")
    manifest = {}
    for key,v in sorted(arrays.items()):
        manifest[key] = [list(v.shape),v.dtype.str,sha(v.tobytes())]
    return sha(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode())


def read(path=SAVED):
    with np.load(path,allow_pickle=False) as t:
        arrays = {k:t[k] for k in t.files}
    require(check(arrays)==PINS, "Wrong depth profiles")
    return arrays


def verify(arrays):
    source = read()
    for key,v in source.items():
        require(key in arrays and np.array_equal(v,arrays[key]), "Mismatch at "+key)
    require(check(arrays)==PINS, "Wrong array types or extra fields")



def attach(arrays, scene):
    """Match marker order, sampling and plane 54 before embedding any trace."""
    key = scene["segment"]+"_"
    yx = registered(scene["marks"],scene)
    require(np.sum(np.all(yx == np.add(scene["start"],192),axis=1)) == 1,
            "Missing field center")
    require(np.array_equal(arrays[key+"yx"],yx), "Mismatched full-size coordinates")
    previous = arrays[key+"previous"]
    require(previous.shape == yx.shape, "Missing historical addresses")
    curves = []
    for col,name in enumerate(("cubic","fresh","nearest")):
        a = arrays[key+name]
        require(a.shape == (len(yx),109) and a.dtype == np.uint8 and
                (col == 2 or np.array_equal(a[:,54],scene["samples"][col])),
                "Depth or center mismatch")
        curves.append(a)
    bounds = arrays[key+"bounds"]
    require(bounds.shape == (len(yx),2) and np.all(bounds == [0,108]),
            "Some linked profiles require additional geometry warnings")
    scene["traces"] = dict(address=yx.tolist(), previous=previous.tolist(),
                           samples=np.stack(curves,axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=Path, required=True, help="Folder of six March depth ZIPs")
    parser.add_argument("--cache", type=Path, required=True, help="Cache for public historical layers")
    parser.add_argument("--fetch", action="store_true", help="Download missing historical tiles")
    args = parser.parse_args()
    computed = recreate(args.depth,args.cache,args.fetch)
    verify(computed)
    print("All 109 planes verified. Manifest", PINS)


if __name__ == "__main__":
    main()
