"""Trace one March patch to the May grid. All surface samples are at depth zero."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
from scipy.spatial.distance import cdist

from coordinates import geometry
from detail import STEP, LevelOne, grid
from oracle import chart_coordinates, linear_ct
from preview import bring, raw_keys
from render import CHUNK, HEADERS, specification
from restore import ROOT, restore_pair, sha, verified_manifest
from stackcheck import require
from windows import HERE, publish

INDEX = "380809836bc3555ec1ed5295a8813364d728e21d9b83f4f3a8593565d8cdd445"
R2 = "306608def3566880dbe4a67f4d08cd6f8357f50deb44d53e24bf35b19782d297"
R2_FILE = "transforms/PHerc0814/20260521123630-to-20260309142202-r2/fit/transform.json"
R2_URL = ("https://raw.githubusercontent.com/ericnyt/vesuvius-volreg-130-atlas/"
          "1cfe2501d32bed079cd22d89124fcf0f7d58a73d/" + R2_FILE)


def database():
    body = (HERE/"location.json.gz").read_bytes()
    require(sha(body)==INDEX,"Location index changed")
    return json.loads(gzip.decompress(body))


def download(path, url, size, validate, fetch):
    """Use only the frozen catalog. Never replace existing cache entries."""
    if fetch and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(url,timeout=60) as stream:
                    data = stream.read(size+1)
                require(len(data)<=size and validate(data),f"Changed public input {url}")
                publish(path,lambda out:out.write(data))
                break
            except FileExistsError:
                break
            except OSError:
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    if not path.is_file():
        raise FileNotFoundError(f"Missing cache input {path}. Use --fetch to populate it.")
    with path.open("rb") as stream:
        body = stream.read(size+1)
    require(len(body)<=size and validate(body),f"Incorrect local input {path}")
    return body


def r2_points(points, transform):
    """March to May in full-resolution XYZ, per the volreg 1.3.0 inverse."""
    require(transform["schema_version"]=="1.3.0"
            and transform["fixed_volume"]=="20260309142202-2.399um-0.2m-78keV-masked.zarr"
            and transform["deformation"]["kernel"]=="-r","Unexpected transform")
    lin = np.linalg.inv(np.vstack((transform["transformation_matrix"],[0.,0.,0.,1.])))[:3]
    target = points @ lin[:,:3].T + lin[:,3]
    data = transform["deformation"]["inverse"]
    center = np.asarray(data["centre"],float)
    aff = np.asarray(data["affine"],float)
    w = np.asarray(data["weights"],float)
    radius = data["scale"]
    knots = (np.asarray(data["control_points"],float)-center) / radius
    for start in range(0,len(points),1024):
        loc = slice(start,start+1024)
        u = (points[loc]-center)/radius
        target[loc] += aff[0] + u @ aff[1:] - cdist(u,knots) @ w
    require(np.isfinite(target).all(),"Non-finite R2 coordinates")
    return target


def check_domain(xyz, level, checksum):
    """Exclude the padded fringe of the last chunk even when its key is present."""
    frames = {
        "March": ("7816e2e2956976d576bc252b995fda7982f8e2987666aea98108f66b296822d2",
                  (23891,23891,74568)),
        "May": ("dedaebb24ccdd85e4fe20515ad70f4099f0713f830b99e21d408d76b7984584a",
                (10142,11039,23361)),
    }
    expected, shape_xyz = frames[level]
    require(checksum==expected, f"Changed {level} header")
    require(np.isfinite(xyz).all() and (xyz>=0).all() and (xyz+1<shape_xyz).all(),
            f"Outside {level} scan. A complete interpolation neighborhood is required.")


def prepare(index, seg, at, cache, work, fetch, r2=False):
    """Prove the two complete 640-square sampling footprints before downloading CT."""
    require(seg in index["charts"],"No paired May mesh for this segment")
    item = index["charts"][seg]
    n,m = np.array(item["shape_fine"]),np.array(item["shape_other"])
    require(len(at)==2 and all(isinstance(v,int) and 320<=v<10**6 for v in at),
            "The 640-pixel window needs 320 pixels above and to the left")
    begin = np.asarray(at)-320
    require(np.all(begin+640<=np.floor(n/STEP+.5)),"Outside the 640-pixel window domain")
    offset = (n/(2*STEP)).astype("f").astype(float)-(np.floor(n/STEP+.5)-1)*.5
    require(offset.tolist()==item["offset"],"Wrong chart origin")
    meshes = verified_manifest()[seg]["meshes"]
    for entry in meshes.values():
        bring(cache,entry["key"]+"/",entry["sha256"],fetch)
    mesh = restore_pair(seg,work/"restored",cache)/Path(meshes["fine"]["key"]).name
    first = grid(mesh)
    require(tuple(n)==first.shape[:2],"Wrong March grid dimensions")
    require(geometry(first,begin,(640,640),offset)[2].all(),
            "Native chart crosses a missing or exterior cell")
    # Use continuous double precision for the independent CT comparison. Native
    # row or column coordinates can differ slightly after its float32 conversion.
    rc = np.indices((640,640)).reshape(2,-1).T+begin
    knots = (rc+offset)*STEP
    xyz,_ = chart_coordinates(knots,first)
    if r2:
        body = download(cache/R2_FILE,R2_URL,700000,lambda b:sha(b)==R2,fetch)
        may = r2_points(xyz,json.loads(body))
    else:
        bring(cache,"",item["grid"],fetch)
        second = grid((cache/next(iter(item["grid"]))).parent)
        require(tuple(m)==second.shape[:2],"Wrong May grid dimensions")
        try:
            may,_ = chart_coordinates((knots+.5)*m/n-.5,second)
        except ValueError as exc:
            raise ValueError("Incomplete paired May grid. To probe the separate R2 projection "
                             "on this March patch, try --r2 --plan.") from exc
    alternate = (may-.5)/2
    _,_,scan,table,_ = specification(seg,"fine")
    require(scan==index["scan"],"Changed March scan")
    check_domain(xyz,"March",table["0/.zarray"])
    check_domain(alternate,"May",index["sha256"]["1/.zarray"])
    march = sorted(raw_keys(xyz))
    high = sorted("1/"+k[2:] for k in raw_keys(alternate))
    missing = set(high)-set(index["etags"])-set(index["sha256"])
    require(not missing,f"{len(missing)} required May blocks missing from the snapshot. No fill used.")
    require(not set(march)-set(table),"Outside verified March block coverage")
    return dict(march=xyz,may=may,mesh=mesh,knots=knots,
                fine={k:table[k] for k in [*HEADERS,*march]},high=high)


def verify_may(body, checksum, etag):
    if len(body)!=CHUNK:
        return False
    if checksum is not None:
        return sha(body)==checksum
    # Single-part S3 object identifier. Used only for transport and cache checks.
    return etag is not None and hashlib.md5(body,usedforsecurity=False).hexdigest()==etag


def sample(index, prepared, cache, fetch):
    """Sample only the blocks needed. Save SHA-256 for any additional catalog items."""
    fine,other = index["scan"],index["other"]
    bring(cache,fine,prepared["fine"],fetch)
    known = index["sha256"]
    pins = {"1/.zarray":known["1/.zarray"]}
    bring(cache,other,pins,fetch)

    def one(name):
        def match(body):
            return verify_may(body,known.get(name),index["etags"].get(name))
        data = download(cache/other/name,ROOT+other+name,CHUNK,match,fetch)
        return name,sha(data)

    with ThreadPoolExecutor(max_workers=3) as pool:
        pins.update(pool.map(one,prepared["high"]))
    march,used = linear_ct(prepared["march"],cache/fine,prepared["fine"],progress=0)
    require(set(used)==set(prepared["fine"])-set(HEADERS),"March block plan mismatch")
    may,used = linear_ct((prepared["may"]-.5)/2,LevelOne(cache/other),
                         {"0/"+k[2:]:v for k,v in pins.items()},progress=0)
    require({"1/"+k[2:] for k in used}==set(prepared["high"]),"May block plan mismatch")
    return march.reshape(640,640),may.reshape(640,640),pins
