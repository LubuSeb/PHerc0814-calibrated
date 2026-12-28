"""Write a full parent mask for the Villa Reader V3 inference command.

Use one checked PHerc0814 August render (coarse or coarse28, resolution 0).
No weights, network inference or scanner volume are needed here. With --roi
in Villa, still pass the full parent mask, never just the requested rectangle.
"""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from canonical import file_hash
from coarse import checked_run
from reader import support, write_raster
from restore import write_json
from windows import require, sha


def export(run, output):
    require(not output.exists() and not output.resolve().is_relative_to(run.resolve()),
            "Use a fresh directory outside the input run")
    segment,mode,cube,grid = checked_run(run)
    layers = cube[6:23]
    mask = support(grid,layers)
    require(mask.shape == cube.shape[1:] and mask.dtype == bool and np.any(mask),
            "Empty or unexpected parent mask")
    record = dict(segment=segment,mode=mode,resolution=0,shape_yx=list(mask.shape),
                  depth=len(cube),indices=list(range(6,23)),layers=sha(layers.tobytes()),
                  support=int(mask.sum()),excluded=int((~mask).sum()),
                  source=file_hash(run/"verified.json"),recipe=file_hash(__file__),
                  definition="Complete mesh cell and nonzero signal in at least one selected layer",
                  scope="255 usable output, 0 excluded. No guarantee about neighboring model inputs.")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        sub = Path(temp)/"parent"
        sub.mkdir()
        record["mask"] = write_raster(sub/"mask.tif",mask.astype("u1")*255)
        write_json(sub/"mask.json",record)
        require(not output.exists(),"Output directory appeared")
        sub.rename(output)
    print(segment,mode,"full mask",mask.shape,record["support"],"usable",output/"mask.tif")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Directory containing stack.zarr and verified.json")
    parser.add_argument("--output",type=Path,required=True,help="New directory for mask.tif and mask.json")
    args = parser.parse_args()
    export(args.run,args.output)


if __name__=="__main__":
    main()
