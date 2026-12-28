"""Independent L0 block support from the mesh. Only for these paired, linear PHerc0814 renders."""
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from restore import GRID_MICRONS, PITCH, verified_manifest
from stackcheck import require


def block_digest(addresses):
    """Hash ordered, local 128-block origins, including clipped edge blocks."""
    return hashlib.sha256(json.dumps(sorted(addresses),separators=(",",":")).encode()).hexdigest()


def predict(mesh, canvas, pitch, origin=(0,0), size=None):
    """Compute full bilinear cells, then project raster centers independently of CT."""
    xyz = np.stack([tifffile.imread(Path(mesh)/(k+".tif"),maxworkers=1) for k in "xyz"])
    vertex = np.all(np.isfinite(xyz) & (xyz >= 0),axis=0)
    cells = vertex[1:,1:] & vertex[1:,:-1] & vertex[:-1,1:] & vertex[:-1,:-1]
    cells = np.pad(cells,((0,2),(0,2)))
    step = float(np.float32(pitch/GRID_MICRONS))
    dims, extent = np.asarray(vertex.shape), np.asarray(canvas)
    require(np.array_equal(np.floor(dims/step+.5),extent), "Canvas and mesh disagree")
    # Match the float32 center used by Villa, even on odd-sized rasters.
    offset = np.asarray(dims/(2*step),np.float32).astype(float)-(extent-1)*.5
    start = np.asarray(origin)
    end = start+(extent if size is None else size)
    require(np.all((start>=0) & (end>start) & (end<=extent)), "Crop outside canvas")
    indices = [((np.arange(a,b)+o)*step).astype("f").astype(int)
               for a,b,o in zip(start,end,offset)]
    y, x = indices
    addresses = []
    eligible = 0
    for row in range(0,len(y),128):
        slide = cells[y[row:row+128,None],x[None]]
        per_block = np.add.reduceat(slide.sum(axis=0),np.arange(0,len(x),128))
        addresses.extend((row,128*int(c)) for c in np.flatnonzero(per_block))
        eligible += int(per_block.sum())
    require(len(addresses)>0, "Empty mesh support")
    return dict(blocks=len(addresses),centers=eligible,digest=block_digest(addresses))


def verify_presence(expected, observed):
    """A missing chunk can have a perfectly self-consistent all-zero pyramid."""
    require(expected["blocks"] == len(observed) and expected["digest"] == block_digest(observed),
            "Level zero has missing or displaced signal blocks. Check the source, renderer and mesh.")


def derive(root):
    """Rebuild the support table from a full set of restored pairs (no CT needed)."""
    table = {}
    for segment, item in verified_manifest().items():
        result = {}
        for mode, pitch in PITCH.items():
            entry = item["meshes"][mode]
            mesh = Path(root) / segment / Path(entry["key"]).name
            for name in ("x.tif","y.tif","z.tif"):
                require(hashlib.sha256((mesh/name).read_bytes()).hexdigest()==entry["sha256"][name],
                        f"Unexpected coordinates {mesh/name}")
            step = float(np.float32(pitch/GRID_MICRONS))
            canvas = np.floor(np.array(item["grid_rc"])/step+.5).astype(int).tolist()
            result[mode] = predict(mesh,canvas,pitch)
            if mode=="fine" and (Path(__file__).parent/(segment+".npz")).exists():
                with np.load(Path(__file__).parent/(segment+".npz"),allow_pickle=False) as data:
                    require(np.array_equal(data["canvas"],canvas), "Different inference grid")
                    result["example"] = predict(mesh,canvas,pitch,data["example"]-128,[384,384])
        table[segment] = result
    return table


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs",type=Path,help="Directory produced by restore.py all")
    print(json.dumps(derive(parser.parse_args().pairs),indent=2))
