"""Write a single review point in the full March scanner frame.

Use via find_point.py. Bookmarks represent the selected grid center. Do not
substitute a snapped point on the other grid. Keep the point in the named
volume, and keep the JSON separate from existing collections and labels.
"""
import json
from pathlib import Path
import uuid

import numpy as np

from coordinates import MARCH, grid_at
from windows import publish, require, sha


def knots(row):
    """Use ideal centers in the archived grid and actual raster centers in the new one."""
    if row["input_grid"]=="archive":
        return (np.asarray(row["archive_yx"],float)+.5)/20
    return (np.asarray(row["fresh_center_on_archive"],float)+.5)/20


def evaluate(grid, position):
    """Interpolate the 3D pin on the bilinear mesh even when one weight is zero."""
    y,x = position
    r,c = int(y),int(x)
    require(0<=y<grid.shape[0]-1 and 0<=x<grid.shape[1]-1,"Point outside mesh")
    corners = grid[r:r+2,c:c+2].astype(float)
    require(corners.shape==(2,2,3) and np.isfinite(corners).all() and (corners>=0).all(),
            "Point lacks a complete cell")
    a,b = y-r,x-c
    return ((1-a)*((1-b)*corners[0,0]+b*corners[0,1]) +
            a*((1-b)*corners[1,0]+b*corners[1,1])).tolist()


def document(row, grid):
    require(row["input_supported"],"No point at this address")
    sid = row["segment"]
    kind = row["input_grid"]
    y,x = row["input_yx"]
    key = row["source_tiff"]+f"#review-v1/{kind}/{y}/{x}"
    label = f"PHerc0814 {sid} {kind} r{y} c{x}"
    xyz = evaluate(grid,knots(row))
    tags = dict(volume_uuid=MARCH,segment=sid,grid=kind,row=str(y),column=str(x),
                use="review",units="full resolution XYZ voxels")
    record = dict(uuid=str(uuid.uuid5(uuid.NAMESPACE_URL,key)),name=label,
                  coordinates=dict(volume_uuid=MARCH,scale_factor=1),
                  tags=tags,color=[1,.63,.1],points={"1":{"p":xyz}})
    return {"vc_pointcollections_json_version":"1","collections":{"1":record}}


def projection(grid, row):
    """Compare the two surface interpolations at the selected coordinate."""
    y,x = knots(row)
    i,j = int(y),int(x)
    a,b = y-i,x-j
    p,q,r,s = grid[i:i+2,j:j+2].astype(float).reshape(4,3)
    gap = float(min(a*b,(1-a)*(1-b))*np.linalg.norm(p+s-q-r))
    return dict(same_uv_triangle_distance_voxels=gap,near_link_limit=gap>=2.49,
                guidance="Verify any automatic link. Use recover_point.py to keep the original address.")


def unique(items):
    result = dict(items)
    require(len(items)==len(result), "Duplicate field in bookmark")
    return result


def read(path):
    """Read one original bookmark or its unmodified Villa export."""
    require(path.is_file() and path.stat().st_size<=65536,"Expected one small JSON bookmark")
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def recover(doc, restored, *, estimate=True):
    """Recover a verified source address. Never choose a nearby triangle."""
    from find_point import locate
    try:
        # Villa serializes a one-point collection with two extra empty
        # adjacency arrays. Accept only the observed empty form.
        original = doc["collections"]["1"]
        require(isinstance(original,dict) and isinstance(original["points"],dict)
                and isinstance(original["points"]["1"],dict),"Expected a saved collection")
        item = dict(original)
        points = item["points"] = dict(item["points"])
        single = points["1"] = dict(points["1"])
        if "windings_linked" in item or "links" in single:
            require(item.pop("windings_linked",None)==[] and single.pop("links",None)==[],
                    "Expected the original single point without adjacency")
        tags = item["tags"]
        kind,sid = tags["grid"],tags["segment"]
        require(type(sid) is str and type(kind) is str,"Invalid bookmark identity")
        yx = [int(tags[key]) for key in ("row","column")]
        row = locate(sid,kind,yx,estimate=estimate)
        require(row["input_supported"],"No support for bookmark")
        grid = grid_at(restored,sid,"fine")
        expected = document(row,grid)
        observed = {**doc,"collections":{**doc["collections"],"1":item}}
        valid = (observed==expected and type(item["coordinates"]["scale_factor"]) in (int,float)
                 and all(type(n) in (int,float) for n in item["points"]["1"]["p"]+item["color"]))
        require(valid, "Bookmark differs from the original grid, frame or XYZ")
    except (KeyError,IndexError,TypeError,OverflowError) as e:
        raise ValueError("Malformed review bookmark") from e
    row["verified_point"] = dict(uuid=item["uuid"],xyz=item["points"]["1"]["p"],
                                 coordinates=item["coordinates"],**projection(grid,row))
    return row


def save(row, restored, path):
    """Write one new JSON. Preserve every existing point collection."""
    require(Path(path).suffix.lower()==".json", "Expected a new .json file")
    require(row["input_supported"],"Point unsupported in the chosen grid. "+row.get("note",""))
    grid = grid_at(restored,row["segment"],"fine")
    result = document(row,grid)
    body = (json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    publish(path,lambda f:f.write(body))
    item = result["collections"]["1"]
    return dict(uuid=item["uuid"],xyz=item["points"]["1"]["p"],
                coordinates=item["coordinates"],sha256=sha(body),**projection(grid,row))
