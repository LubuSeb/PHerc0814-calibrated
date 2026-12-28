"""Exploratory controls on the same fifteen sites, following detail.py all --save.

Recompute compact interpolants from the published archive. Change the fit or
spectral window, and fit archive-only predictors on four of the five charts.
All models and perturbations here are post hoc. There are no ink labels.
"""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from detail import (PIN, STEP, CENTER, HIGH, FY, FX, archive, coefficients, cosine, fit)
from detail_gallery import check, verify, REFERENCE
from preview import bring, pinned
from restore import sha, write_json
from stackcheck import require

METHODS = ("linear","keys","cubic","lanczos4")
HALF = HIGH & ((FX>0) | ((FX==0)&(FY>0)))


def filter_axis(pos,n,radius):
    indices = np.floor(pos).astype(int)[:,None]+np.arange(1-radius,radius+1)
    require(np.all((indices>=0)&(indices<n)), "Missing interpolation halo")
    d = abs(pos[:,None]-indices)
    if radius==2:
        w = np.where(d<=1,1.5*d**3-2.5*d**2+1,-.5*d**3+2.5*d**2-4*d+2)
    else:
        w = np.sinc(d)*np.sinc(d/radius)
    w[d>=radius] = 0
    return indices,w/w.sum(axis=1,keepdims=True)


def controls(case, cache, data):
    bring(cache,case["arch_prefix"],case["archive"],False)
    origin = np.array(case["origin"])+case["offset"]
    uv = (np.arange(640)[:,None]+origin)*STEP*20-.5
    start, stop = np.floor(uv[0]).astype(int)-10,np.ceil(uv[-1]).astype(int)+11
    old = archive(cache/case["arch_prefix"],case["archive"],start,stop)
    row,col = (uv-start).T
    xy = np.meshgrid(row,col,indexing="ij")
    data["linear"] = ndimage.map_coordinates(old,xy,order=1,mode="mirror").clip(0,255)
    for name,radius in [("keys",2),("lanczos4",4)]:
        r,a = filter_axis(row,old.shape[0],radius)
        c,b = filter_axis(col,old.shape[1],radius)
        temp = (old[r]*a[:,:,None]).sum(1)
        data[name] = (temp[:,c]*b[None,:,:]).sum(2).clip(0,255)


def crop(a,sh=(0,0)):
    y,x = sh
    return a[128+y:512+y,128+x:512+x].astype(float)


def difference(a,b,t):
    v,c = cosine(a,t),cosine(b,t)
    return dict(fresh=v, archive=c, delta=v-c)


def stress(data,case):
    direct,cubic,other = (data[k] for k in ("fresh","cubic","target"))
    d,a = [coefficients(v,CENTER,HIGH) for v in (direct,cubic)]
    shift = tuple(case["shift"])
    out = {}
    for key in METHODS:
        b = fit(data[key],other)
        if key=="cubic":
            require(b==shift,"Original shift changed")
        result = difference(d,a,coefficients(other,CENTER,HIGH,b))
        out["fit_"+key] = dict(**result,shift=b)
        out["control_"+key] = difference(d,coefficients(data[key],CENTER,HIGH),
                                        coefficients(other,CENTER,HIGH,shift))
    center = np.stack((crop(direct),crop(cubic),crop(other,shift)))
    taper = np.outer(np.hanning(384),np.hanning(384))
    spec = fft.fft2((center-center.mean((1,2),keepdims=True))*taper,norm="ortho",workers=1)
    y,x = np.meshgrid(np.fft.fftfreq(384),np.fft.fftfreq(384),indexing="ij")
    for start in (12,14,16):
        keep = (np.hypot(y,x)<=.29)&(np.maximum(abs(x),abs(y))>=start/64)
        out[f"single_window_{start}"] = difference(*spec[:,keep])
    # Remove a square of low DCT frequencies from the scored center alone.
    enc = fft.dctn(center,axes=(1,2),norm="ortho",workers=1)
    cutoff = np.maximum(*np.indices((384,384)))/768.
    inner = [(r-128,c-128) for r,c in CENTER]
    for p in (.14,.16):
        low = fft.idctn(enc*(cutoff<=p),axes=(1,2),norm="ortho",workers=1)
        out[f"remove_{p}"] = difference(*(coefficients(v,inner,HIGH) for v in center-low))
    return out


def train_inputs(data,case):
    # Per-field features from the archive only. First 4 are interpolants, next
    # 32 translate them. Last 24 modulate cubic and central differences by
    # the lattice phase. Only the training charts supply regression targets.
    blocks = [(y-128,x-128) for y,x in CENTER]
    def unit(a):
        vec = np.ascontiguousarray(coefficients(a,blocks,HALF)).view(float)
        return vec/np.linalg.norm(vec)
    v = unit(crop(data["fresh"]))
    t = unit(crop(data["target"],case["shift"]))
    cols = [unit(crop(data[k])) for k in METHODS]
    cols += [unit(crop(data[k],(i,j))) for k in METHODS for i,j in product((-1,0,1),repeat=2) if i or j]
    origin = np.asarray(case["origin"])+case["offset"]
    r,c = 2*np.pi*((np.mgrid[128:512,128:512]+origin[:,None,None])*(20*STEP)-.5)
    b = data["cubic"]
    for a in [crop(b),crop(b,(1,0))-crop(b,(-1,0)),crop(b,(0,1))-crop(b,(0,-1))]:
        parts = a.reshape(6,64,6,64)
        a = (parts-parts.mean((1,3),keepdims=True)).reshape(384,384)
        cols += [unit(a*f(x)) for x in (r,c,r+c,r-c) for f in (np.cos,np.sin)]
    matrix = np.column_stack(cols)
    return matrix.T@matrix, matrix.T@np.column_stack([v,t]), float(v@t)


def leave_one_chart_out(info, rows):
    for name,(g,u,s) in info.items():
        others = [v for k,v in info.items() if k.split("-")[0]!=name.split("-")[0]]
        require(len(others)==12,"Incomplete training set")
        for count in (4,36,60):
            a = sum(x[:count,:count] for x,_,_ in others)
            b = sum(x[:count] for _,x,_ in others)
            w = np.linalg.solve(a+1e-8*np.linalg.eigvalsh(a)[-1]*np.eye(count),b)
            for column,target in enumerate(("fresh","target")):
                h = w[:,column]
                h = h/np.sqrt(h@g[:count,:count]@h)
                result = float(h@u[:count,1])
                rows[name][f"ridge_{count}_{target}"] = dict(fresh=s,archive=result,delta=s-result)


def evaluate(run,cache):
    pins = Path(__file__).with_name("detail-pins.json.gz").read_bytes()
    require(sha(pins)==PIN,"Changed study")
    cases = json.loads(gzip.decompress(pins))["cases"]
    ref = pinned("detail-reference.json",REFERENCE)
    report = json.loads((run/"agreement.json").read_bytes())
    rows,info = {},{}
    for name,case in sorted(cases.items()):
        check(report["fields"][name],case)
        with np.load(run/name/"fields.npz",allow_pickle=False) as pack:
            data = dict(pack)
        verify(data,case,ref[name])
        controls(case,cache,data)
        rows[name] = stress(data,case)
        info[name] = train_inputs(data,case)
        print(name,flush=True)
    leave_one_chart_out(info,rows)
    summary = {}
    for key in next(iter(rows.values())):
        column = [r[key] for r in rows.values()]
        avg = {t:float(np.mean([c[t] for c in column])) for t in ("fresh","archive","delta")}
        summary[key] = dict(**avg,higher=sum(c["delta"]>0 for c in column))
        print(key,round(avg["delta"],6),summary[key]["higher"])
    return dict(study=PIN,note="Post hoc checks on the same fields",summary=summary,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    require(not args.output.exists(),"Use a new report")
    write_json(args.output,evaluate(args.run,args.cache))
