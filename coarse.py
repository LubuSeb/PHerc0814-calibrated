"""Read the calibrated 9.362 µm run, checking all level-zero cells and pitch.

Both the archive-depth (28) and centered (29) runs are supported. Changing
the depth changes the position of every plane. Keep their results separate.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from canonical import file_hash
from restore import sha, verified_manifest, PITCH, GRID_MICRONS
from render import specification
from stackcheck import require, read_tile, check_registration, check_v2_root

HERE = Path(__file__).resolve().parent
REFERENCE = "01e2f0d32e71605a661dd26a3d0d5951e4a0ae1d31c9017fd5d5f6698ecf1522"


def checked_run(run):
    pins = (HERE / "coarse-inputs.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(pins)==REFERENCE, "Wrong coarse reference")
    path = run / "stack.zarr"
    check_v2_root(path)
    proof = json.loads((run / "verified.json").read_bytes())
    segment, mode = proof["id"], proof["mode"]
    require(mode in ("coarse28","coarse") and proof["origin_yx"]==[0,0], "Expected a full 9.362 µm run")
    reference = json.loads(pins)[segment][mode]
    require(proof["launch"]==file_hash(run / "launch.json"), "Changed rendering recipe")
    require(proof["level0_sha256"]==reference["level0"], "Unrecognized level zero")
    info = verified_manifest()[segment]
    mesh = run / "restored" / segment / Path(info["meshes"]["coarse"]["key"]).name
    _,spec,scan,_,stamp = specification(segment,mode)
    recipe = json.loads((run / "launch.json").read_bytes())
    require(recipe["mesh"]==spec["mesh_sha256"] and recipe["scan"]==scan and recipe["manifest"]==stamp,
            "Unexpected T2 input recipe")
    for name,pin in spec["mesh_sha256"].items():
        require(file_hash(mesh/name)==pin, f"Changed mesh {name}")
    coords = []
    for k in "xyz":
        name = k+".tif"
        pin = info["meshes"]["coarse"]["sha256"][name]
        require(file_hash(mesh/name)==pin, f"Wrong geometry {name}")
        coords.append(tifffile.imread(mesh/name,maxworkers=1))
    grid = np.stack(coords,axis=-1)
    require(json.loads((mesh/"meta.json").read_bytes())["scale"]==[PITCH["coarse"]/GRID_MICRONS]*2, "Uncorrected pitch")
    files = proof["files"]

    def get(key):
        raw = (path/key).read_bytes()
        require(sha(raw)==files[key], f"Changed file {key}")
        return raw

    get(".zgroup")
    attrs = json.loads(get(".zattrs"))
    check_registration(attrs,9.362)
    header = json.loads(get("0/.zarray"))
    nz, ny, nx = reference["shape"]
    require(nz==(28 if mode=="coarse28" else 29) and (ny,nx)==tuple(20*j for j in grid.shape[:2]),
            "Grid mismatch")
    transform = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    require(attrs["canvas_size"]==[nx,ny] and attrs["source_group"]==0 and attrs["num_slices"]==nz
            and attrs["slice_step"]==1 and transform[0]["scale"]==[9.362]*3
            and transform[1]["translation"]==[0]*3, "Unexpected calibration")
    require(header["chunks"]==[nz,128,128] and header["shape"]==[nz,ny,nx]
            and header["dtype"]=="|u1" and header["fill_value"]==0 and header["order"]=="C"
            and header["dimension_separator"]=="/" and header["compressor"]["id"]=="blosc"
            and not header["filters"] and header["zarr_format"]==2, "Unexpected encoding")
    chunks = {key for key in files if key.startswith("0/0/")}
    require(chunks=={f.relative_to(path).as_posix() for f in (path/"0/0").rglob("*") if f.is_file()},
            "Missing or unexpected chunks")
    cube = np.zeros((nz,ny,nx),np.uint8)
    decoded = hashlib.sha256()
    for y in range(0,ny,128):
        for x in range(0,nx,128):
            name = f"0/0/{y//128}/{x//128}"
            tile = cube[:,y:y+128,x:x+128]
            if name in chunks:
                tile[:] = read_tile(get(name),header["chunks"])[:,:tile.shape[1],:tile.shape[2]]
            decoded.update(tile.tobytes())
    require(decoded.hexdigest()==reference["level0"], "Raster mismatch")
    require(sha(cube[6:23].tobytes())==reference["layers"], "Reader inputs differ")
    return segment, mode, cube, grid
