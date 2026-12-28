"""Choose a candidate from perimeter content alone. Evaluate the untouched interior."""
from itertools import product

import numpy as np
from scipy import fft

from detail import BORDER, CENTER, TAPER
from stackcheck import require

SHIFTS = tuple(product(range(-4,5),repeat=2))
NEAR = ([(y,x) for y in (32,544) for x in range(96,481,64)]+
        [(y,x) for x in (32,544) for y in range(96,481,64)])
Y,X = np.meshgrid(np.fft.fftfreq(64),np.fft.rfftfreq(64),indexing="ij")
R = np.hypot(X,Y)
EDGE = np.maximum(abs(X),abs(Y))
HALF = (X>0) | ((X==0)&(Y>0))
BANDS = {"low":HALF&(R>=2/64)&(R<=.10),
         "middle":HALF&(R>.10)&(EDGE<12/64),
         "high":HALF&(EDGE>=12/64)&(R<=.29)}


def unit(a):
    flat = a.ravel()
    length = np.sqrt(np.sum(flat*flat))
    require(length>0 and np.isfinite(length),"Undefined placement on flat or non-finite data")
    return flat/length


def features(a, tiles, shift=(0,0), test=False, spatial=False):
    dy,dx = shift
    v = np.stack([a[y+dy:y+dy+64,x+dx:x+dx+64] for y,x in tiles]).astype(float)
    require(v.shape==(len(tiles),64,64),"Truncated samples")
    v -= v.mean((1,2),keepdims=True)
    spec = fft.rfft2(v*TAPER,norm="ortho",workers=1)
    out = {k:unit(np.ascontiguousarray(spec[:,b]).view(float))
           for k,b in BANDS.items() if test or k!="middle"}
    if spatial:
        out["ncc"] = unit(v)
    return out


def rank(curve):
    """Prefer short moves and then lexicographic row and column on exact ties."""
    require(len(curve)==len(SHIFTS) and np.isfinite(curve).all(),"Invalid score curve")
    i,j = sorted(range(len(curve)),key=lambda i:(-curve[i],sum(n*n for n in SHIFTS[i]),SHIFTS[i]))[:2]
    return dict(shift=list(SHIFTS[i]),score=float(curve[i]),margin=float(curve[i]-curve[j]),
                runner_up=list(SHIFTS[j]),curve=list(map(float,curve)))


def propose(images, target, controls=False):
    """All candidates use one target. The optional controls run on the identical search."""
    require(target.shape==(640,640) and images and all(a.shape==target.shape for a in images.values()),
            "Expected complete 640 by 640 planes")
    predictions = {}
    for layout,tiles in ([("outer",BORDER),("near",NEAR)] if controls else [("outer",BORDER)]):
        ref = [features(a,tiles,spatial=controls) for a in images.values()]
        bank = {k:np.stack([f[k] for f in ref]) for k in ref[0]}
        curves = {k:np.empty((len(images),len(SHIFTS))) for k in bank}
        for n,shift in enumerate(SHIFTS):
            other = features(target,tiles,shift,spatial=controls)
            for k,vector in other.items():
                curves[k][:,n] = np.einsum("ij,j->i",bank[k],vector,optimize=False)
        curves["balanced"] = (curves["low"]+curves.pop("high"))*.5
        for i,name in enumerate(images):
            for method,curve in curves.items():
                predictions[f"{layout}_{name}_{method}"] = rank(curve[i])
    return predictions


def measurements(march,may,choices):
    """Use one fixed March reference for every choice, including the archive controls."""
    base = features(march,CENTER,test=True)
    done = {}
    scores = {}
    for key,item in {"zero":{"shift":[0,0]},**choices}.items():
        shift = tuple(item["shift"])
        require(shift in SHIFTS,"Shift exceeded the search area")
        if shift not in done:
            target = features(may,CENTER,shift,test=True)
            done[shift] = {k:float(np.sum(base[k]*target[k])) for k in BANDS}
        scores[key] = dict(shift=list(shift),**done[shift])
    return scores


def warnings_for(match,zero,candidate):
    flags = []
    if 4 in map(abs,match["shift"]):
        flags.append("Search limit reached. The local translation may be larger.")
    if match["score"]<=0 or match["margin"]<=1e-10:
        flags.append("Weak or tied perimeter match. There is no clear local preference.")
    if candidate["high"]<=0:
        flags.append("The two centers lack positive fine-detail agreement.")
    if candidate["high"]<zero["high"]:
        flags.append("Fine-detail agreement falls after the move.")
    if any(candidate[k]<zero[k] for k in ("middle","low")):
        flags.append("Broader features agree less after the move.")
    return flags
