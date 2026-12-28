"""Independent CT sampler. Group all trilinear lookups by physical storage block.
The on-disk manifest is an allow-list. A missing referenced block is fatal."""
from pathlib import Path
import hashlib, itertools, json, time
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, code):
    with open(path, "rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == code, path)


def chart_coordinates(rc, xyz_grid):
    """Use bilinear points and interpolated unit vertex normals, positive U x V."""
    # Direct expressions in float64, independent of the renderer's tiling and interpolation code.
    xyz = np.asarray(xyz_grid, dtype=float).copy()
    xyz[xyz[...,0] == -1] = np.nan
    def unit(v):
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.divide(v, length, out=np.full_like(v,np.nan), where=length>0)
    def derivative(axis):
        a,b = np.roll(xyz,1,axis=axis), np.roll(xyz,-1,axis=axis)
        if axis:
            a[:,0] = np.nan
            b[:,-1] = np.nan
        else:
            a[0] = np.nan
            b[-1] = np.nan
        # Central and one-sided stencils differ by a positive scale factor. Normalization removes it.
        return np.where(np.isfinite(b),b,xyz)-np.where(np.isfinite(a),a,xyz)
    normal = unit(np.cross(derivative(1),derivative(0)))
    base = np.floor(rc).astype(int)
    require(np.all((base>=0)&(base+1<xyz.shape[:2])),"Grid address outside mesh")
    y,x = base.T
    f = rc-base
    rows,cols = f.T
    def interp(field):
        val = np.zeros((len(f),3),dtype=float)
        for i,j in itertools.product((0,1),repeat=2):
            weight = (rows if i else 1-rows)*(cols if j else 1-cols)
            val += field[y+i,x+j]*weight[:,None]
        return val
    point, orientation = interp(xyz), unit(interp(normal))
    require(np.isfinite(point).all(), "Incomplete cell")
    return point, orientation


def linear_ct(points, source, pins, progress=256):
    tic = time.perf_counter()
    meta = source/"0/.zarray"
    verify(meta,pins["0/.zarray"])
    header = json.loads(meta.read_bytes())
    require(header["chunks"]==[128]*3 and header["order"]=="C" and header["dtype"]=="|u1"
            and header["compressor"] is None and not header["filters"] and header["dimension_separator"]=="/",
            "Wrong scan storage")
    shape = np.asarray(header["shape"],np.int64)
    zyx = np.ascontiguousarray(points[:,::-1])
    require(np.all((zyx>=0)&(zyx+1<shape)),"Outside verified CT")
    origin = np.floor(zyx).astype(np.int32)
    frac = zyx-origin
    counts = (shape+127)//128
    stride = np.array([counts[1]*counts[2],counts[2],1])
    require(np.prod(counts)<2**31,"Too many blocks")
    require(len(points)*8<2**31, "Too many observations")
    m = len(points)
    codes = np.empty((8,m),np.int32)
    within = np.empty_like(codes)
    weights = np.empty((8,m),float)
    for n, off in enumerate(itertools.product((0,1),repeat=3)):
        raw = origin+np.array(off,np.int32)
        codes[n] = (raw//128)@stride
        within[n] = (raw%128)@np.array([128*128,128,1],np.int32)
        weights[n] = np.prod(np.where(off,frac,1-frac),axis=1)
    require(np.max(np.abs(weights.sum(0)-1))<2e-15, "Weights")
    codes = codes.ravel()
    within = within.ravel()
    order = np.argsort(codes,kind="stable")
    sequence = codes[order]
    first = np.r_[0,np.flatnonzero(sequence[1:]!=sequence[:-1])+1,len(sequence)]
    values = np.empty(8*m,dtype=np.uint8)
    used = []
    for j,(a,b) in enumerate(zip(first[:-1],first[1:]),1):
        z,y,x = np.unravel_index(sequence[a],counts)
        key = f"0/{z}/{y}/{x}"
        signature = pins[key]
        body = (source/key).read_bytes()
        require(len(body)==128**3 and hashlib.sha256(body).hexdigest()==signature,key)
        target = order[a:b]
        values[target] = np.frombuffer(body,np.uint8)[within[target]]
        used.append(key)
        if progress and j%progress==0:
            print("CT",j,len(first)-1,"blocks",round(time.perf_counter()-tic,1),"s",flush=True)
    require(len(used)==len(set(used)), "Reused storage block")
    y = (weights*values.reshape(8,m)).sum(axis=0)
    return y,used
