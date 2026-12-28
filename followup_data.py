"""Read the seven sets of sealed native, Gaussian and resampled scores."""
import io
from pathlib import Path

import numpy as np

from pinned_labels import role_grid
from sampling_followup import MODES, verify
from windows import require, sha


def predictions(folder, order, seal):
    """Check all three methods in the same grid and frozen core order."""
    origins = np.asarray(order,dtype="<i4")
    n = len(order)
    require(n==seal["cores"] and origins.shape==(n,2) and set(seal["modes"])==set(MODES),
            "Wrong core population")
    result = dict(origin=origins,group=origins//512*512)
    for k in MODES:
        path = Path(folder)/(k+".npz")
        raw = path.read_bytes()
        record = seal["modes"][k]
        require(sha(raw)==record["file"],f"Wrong {k} map")
        with np.load(io.BytesIO(raw),allow_pickle=False) as t:
            require(sorted(t.files)==["origin","score","support"], "Unexpected arrays")
            xy,p,s = t["origin"],t["score"],t["support"]
        require(xy.dtype==np.dtype("<i4") and np.array_equal(xy,origins)
                and p.dtype==np.dtype("<f4") and p.shape==s.shape==(n,128,128)
                and s.dtype==bool and s.all() and int(s.sum())==record["valid"]
                and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,
                "Unexpected coverage, score or origin")
        require(all(sha(x.tobytes())==record[name] for name,x in
                    (("probabilities",p),("origins",xy),("support",s))),"Array signature mismatch")
        result[k] = p
    return result


def confirmed_masks(spec, order, seal, cache, fetch):
    """All selected cores have 512-square context. Check 640 separately."""
    strict = np.ones(len(order),bool)
    for name in ("supervision","validation"):
        grid = role_grid(spec,name,cache,fetch)
        for i,(y,x) in enumerate(order):
            require(grid.crop(y-192,x-192,512).all(),f"Missing {name} context")
            room = y>=256 and x>=256 and y+384<=grid.height and x+384<=grid.width
            strict[i] &= room and grid.crop(y-256,x-256,640).all()
    require(sha(strict.tobytes())==seal["strict_mask"] and strict.sum()==seal["strict"],
            "Validation interior differs from the frozen locations")
    return strict


def load_chart(model, spec, cfg, seal, coverage, cache, fetch):
    """Verify coverage and the exact label domain before reading target pixels."""
    order = cfg["cores"]
    require(list(spec["shape"])==cfg["shape"],"Unexpected label dimensions")
    cases = coverage["cases"]
    require(coverage["plan"]==seal["plan"] and coverage["source"]==seal["input"]
            and set(cases)=={f"{y},{x}" for y,x in order}
            and all(row==dict.fromkeys(("128","384","400","512","640"),0)
                    for row in cases.values()),"Expected measured full raw support through 640")
    result = predictions(model,order,seal)
    result["include"] = np.ones(len(order),bool)
    result["strict"] = confirmed_masks(spec,order,seal,cache,fetch)
    mask = role_grid(spec,"inklabels",cache,fetch)
    result["labels"] = np.stack([mask.crop(y,x,128) for y,x in order])
    require(sha(result["labels"].tobytes())==spec["target"], "Unexpected binary ink mask")
    verify(result)
    return result
