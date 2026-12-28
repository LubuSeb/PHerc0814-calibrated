"""Optional Reader V3 maps on a calibrated 9.362 µm stack.

A fixed CPU implementation for numerical comparisons. No test-time
augmentation or reader retraining. The two depth phases stay separate.
"""
import argparse
import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import numpy as np
import tifffile

from canonical import file_hash, VILLA
from coarse import checked_run, HERE
from restore import sha, write_json
from stackcheck import require

MODEL = "domenicor046/reader-v3"
REVISION = "aee1d64bced4eb35546348f3d276b9e2a0b99c46"
CHECKPOINT = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
FACTORY = "2a99c451cdd3b19de778685994922302859b753a8b4d86b829e48023565ca1b9"
SIDE = 384


def network(villa, weights):
    import torch

    require(file_hash(weights)==CHECKPOINT, "Wrong Reader V3 checkpoint")
    code = (HERE / "villa_sources.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha(code)==FACTORY, "Wrong Villa source list")
    root = villa.resolve() / "vesuvius/src"
    for name,pin in json.loads(code).items():
        require(sha((root/name).read_bytes().replace(b"\r\n",b"\n"))==pin,
                f"Check the pinned Villa checkout at {name}")
    # Execute as a script in its own interpreter. Only the inference model and
    # its dependencies are needed, without optional training package imports.
    for name in ("vesuvius","vesuvius.ink_detection","vesuvius.ink_detection.models",
                 "vesuvius.models","vesuvius.models.build","vesuvius.models.utilities"):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = package
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    checkpoint = torch.load(weights,map_location="cpu",weights_only=True)
    # The published inference loader prefers an EMA or alternate state if present.
    from collections.abc import Mapping
    keys = ("ema_model", "state_dict", "model_state_dict", "model")
    selected = next((k for k in keys if isinstance(checkpoint.get(k),Mapping)),None)
    require(selected=="model","Unexpected checkpoint state selection")
    spec = checkpoint["config"]
    require(list(spec["patch_size"])==[17,SIDE,SIDE] and spec["image_normalization"]==
            {"mode":"robust_mad","percentile_lower":1.0,"percentile_upper":99.0},
            "Unexpected input recipe")
    with contextlib.redirect_stdout(io.StringIO()):
        model = make_model(InkConfig.from_mapping(spec))
    model.load_state_dict(checkpoint["model"],strict=True)
    return model.eval()


def normalize(x):
    low,median,high = np.percentile(x,(1.,50.,99.))
    b = np.clip(x,low,high)
    mad = np.median(np.abs(b-median))
    scale = next(v for v in (1.4826*mad,float(x.std()),(high-low)*.5,1.) if v>=1.e-6)
    return ((b-median)/scale).astype("f")


def starts(n):
    require(n>=SIDE,"Expected a full chart")
    return sorted(set(range(0,n-SIDE+1,SIDE//2)) | {n-SIDE})


def predict(model, layers):
    import torch
    require(layers.shape[0]==17 and layers.dtype==np.uint8, "Supply the central 17 CT planes")
    shape = layers.shape[1:]
    v = torch.hann_window(SIDE,periodic=False,dtype=torch.float32)
    weights = torch.outer(v,v)
    w = (weights/weights.max()).clamp(min=.001).numpy()
    total = np.zeros(shape,np.float32)
    acc = np.zeros_like(total)
    views = list(itertools.product(*map(starts,shape)))
    nonempty = 0
    with torch.inference_mode():
        for j,(r,c) in enumerate(views,1):
            box = np.s_[r:r+SIDE,c:c+SIDE]
            raw = layers[(slice(None),*box)]
            if raw.any():
                x = torch.from_numpy(np.ascontiguousarray(normalize(raw)))[None,None]
                y = model(x)["ink"][0,0].float().sigmoid().numpy()
                require(y.shape==w.shape and np.isfinite(y).all(), "Invalid inference output")
                acc[box] += w*y
                total[box] += w
                nonempty += 1
            if j%25==0:
                print("Windows", j, "/", len(views), flush=True)
    scores = np.divide(acc,total,out=np.zeros_like(acc),where=total>0)
    require(np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.00001,"Scores out of range")
    return np.clip(scores,0,1), (total>0), dict(total=len(views), nonempty=nonempty)


def support(grid, layers):
    # For 20 pixels per interval, (pixel+.5)/20 always falls within one cell.
    valid = np.isfinite(grid).all(2) & (grid[...,0]>=0)
    cells = valid[1:,1:] & valid[1:,:-1] & valid[:-1,1:] & valid[:-1,:-1]
    core = np.pad(cells,((0,1),(0,1))).repeat(20,0).repeat(20,1)
    usable = layers.any(axis=0)
    require(core.shape==usable.shape and np.all(core|~usable), "Check raster and surface alignment")
    return core & usable


def write_raster(path, image):
    resolution = 10000/9.362
    tifffile.imwrite(path,image,photometric="minisblack",metadata=None,tile=(256,256),
                     resolution=(resolution,resolution),resolutionunit="CENTIMETER",
                     compression="zlib",maxworkers=1)
    read = tifffile.imread(path,maxworkers=1)
    require(read.dtype==image.dtype and np.array_equal(read,image), "TIFF round trip")
    return dict(sha256=file_hash(path),pixels=sha(image.tobytes()),dtype=str(image.dtype))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Directory from render.py coarse or coarse28")
    parser.add_argument("--villa",type=Path,required=True,help="Local Villa checkout")
    parser.add_argument("--weights",type=Path,required=True,help="Original reader-v3.pth")
    parser.add_argument("--output",type=Path,required=True,help="New directory, outside the mesh and run")
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.resolve().is_relative_to(args.run.resolve())
            and args.threads>0, "Use a fresh destination outside the run, and positive thread count")
    segment,mode,cube,grid = checked_run(args.run)
    layers = cube[6:23]
    mask = support(grid,layers)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    model = network(args.villa,args.weights)
    scores,covered,counts = predict(model,layers)
    require(np.all(covered[mask]) and np.any(mask), "Missed valid pixels")
    encoded = np.rint(scores*65535).astype("<u2")
    meta = dict(segment=segment,mode=mode,volume="20250804134230",model=MODEL,revision=REVISION,
                checkpoint=CHECKPOINT,villa=VILLA,source_list=FACTORY,script=file_hash(__file__),
                proof=file_hash(args.run/"verified.json"),planes=[6,23],plane_interval="half-open",
                window=SIDE,stride=SIDE//2,windows=counts,direction="forward on flipped render",
                layers=sha(layers.tobytes()),shape_yx=list(mask.shape),nominal_pitch_um=9.362,
                zero_based_mesh="(pixel_yx + 0.5) / 20",stack_center_index=(len(cube)-1)/2,
                input_center_index=14,input_center_offset_um=(14-(len(cube)-1)/2)*9.362,
                positive_axis="along the flipped normal",
                support=int(mask.sum()),threads=args.threads,numpy=np.__version__,torch=torch.__version__,
                unmasked_u16=sha(encoded.tobytes()),files={},
                note="Valid only where mask.tif == 255. Divide probability_u16.tif by 65535.")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp)/"reader"
        dest.mkdir()
        encoded[~mask] = 0
        for name,val in (("probability_u16",encoded),("score",np.where(mask,scores*255,0).astype("u1")),
                         ("mask",mask.astype("u1")*255)):
            key = name+".tif"
            meta["files"][key] = write_raster(dest/key,val)
        write_json(dest/"registration.json",meta)
        require(not args.output.exists(), "Use a fresh output directory")
        dest.rename(args.output)
    print(segment,mode,"verified",meta["support"],"center sites",meta["unmasked_u16"])


if __name__=="__main__":
    main()
