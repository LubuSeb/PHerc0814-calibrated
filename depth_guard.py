"""Find the usable depth interval under two local orientation tests.

Use the NPZ from read_stack.py or render_patch.py plus its corrected meshes.
The result describes the local Jacobian of the ideal linear surface. It
does not determine sheet identity, physical clearance or ink-bearing side.
"""
import argparse
from pathlib import Path

import numpy as np

from canonical import file_hash
from context import normals, minimum
from coordinates import grid_at
from read_stack import MODES, slab
from render import layer_reference
from restore import GRID_MICRONS, PITCH, verified_manifest
from windows import publish, require


def planes(mode):
    n = MODES[mode]
    return np.arange(n) - (n-1)/2


def mesh_at(root, segment, mode):
    kind = "fine" if mode == "fine" else "coarse"
    v = grid_at(root, segment, kind).astype(float)
    v[v[...,0] == -1] = np.nan
    return v, normals(v)


def axis(n, full, start, size, mode):
    kind = "fine" if mode == "fine" else "coarse"
    step = float(np.float32(PITCH[kind]/GRID_MICRONS))
    require(int(n/step+.5)==full and 0<=start<start+size<=full, "Invalid grid or crop")
    offset = float(np.float32(n/(2*step))) - (full-1)/2
    vals = ((np.arange(start,start+size)+offset)*step).astype("f").astype(float)
    require(np.all((vals>=0)&(vals<n)), "Coordinates outside the mesh array")
    return vals


def coefficients(grid, n, v, u):
    """Quadratics for the changing area vector along each reference axis."""
    i, j = v.astype(int), u.astype(int)
    a, b = (u-j)[:,None], (v-i)[:,None]

    def diff(t):
        p, q, r, s = t[i,j], t[i,j+1], t[i+1,j], t[i+1,j+1]
        lower, upper = p + a*(q-p), r + a*(s-r)
        return (lower + b*(upper-lower),
                (q-p) + b*((s-r)-(q-p)), upper-lower)

    def dot(l,r):
        return np.einsum("ij,ij->i",l,r)

    _, x, y = diff(grid)
    h, dx, dy = diff(n)
    length = np.linalg.norm(h,axis=1)
    require(np.all(length>0), "Cannot normalize this interpolated direction")
    w = h / length[:,None]

    def dw(t):
        return (t-w*dot(t,w)[:,None])/length[:,None]

    wx, wy = dw(dx), dw(dy)
    c = np.cross(x,y)
    b1 = -np.cross(wx,y) - np.cross(x,wy)
    a1 = np.cross(wx,wy)
    require(np.isfinite(c).all() and np.all(dot(c,c)>0), "Degenerate cell")
    return tuple((dot(a1,d),dot(b1,d),dot(c,d)) for d in (w,c))


def risks(coeff, left, right):
    """Bits 1 and 2 flag nonpositive margins on the two axes."""
    a,b = coeff
    return ((minimum(*a,left,right)<=0).astype("u1")
            + 2*(minimum(*b,left,right)<=0).astype("u1"))


def depths(coeff, mode):
    """Largest plane interval joined continuously to offset zero.

    The interval can be empty, even on a supported mesh. For even depth,
    each central plane is evaluated from the half-step origin.
    """
    offsets = planes(mode)
    lo, hi = slab(mode)
    model = risks(coeff, offsets[lo], offsets[hi-1])
    full = risks(coeff, offsets[0], offsets[-1])
    first = np.zeros_like(full,dtype="i2")
    last = np.full_like(first,len(offsets)-1)
    bad = np.flatnonzero(full)
    if bad.size:
        side = tuple(tuple(a[bad] for a in axis) for axis in coeff)
        a = np.full(bad.size,len(offsets),dtype="i2")
        b = np.full(bad.size,-1,dtype="i2")
        for z,d in enumerate(offsets):
            ok = risks(side,min(0.,d),max(0.,d))==0
            a[ok] = np.minimum(a[ok],z)
            b[ok] = z
        a[b<0] = -1
        first[bad], last[bad] = a,b
    require(np.array_equal(model==0,(first>=0)&(first<=lo)&(last>=hi-1)),
            "Depth interval disagrees with model bounds")
    return first,last,model,full


def check_crop(path):
    with np.load(path,allow_pickle=False) as t:
        sid,mode = str(t["segment"]),str(t["mode"])
        require(mode in MODES and sid in verified_manifest(), "Unknown segment or mode")
        start = t["start_yx"]
        require(start.shape==(2,) and start.dtype.kind in "iu", "Bad crop origin")
        full = layer_reference(sid,mode)["shape"]
        require(np.array_equal(t["full_zyx"],full), "Unexpected volume shape")
        z = t["depth_zyx"]
        require(z.ndim==3 and z.dtype==np.uint8 and z.shape[0]==MODES[mode],
                "Unexpected crop depth or type")
        require(all(0<=int(x)<int(x)+k<=b for x,k,b in zip(start,z.shape[1:],full[1:],strict=True)),
                "Crop is outside the grid")
        p = PITCH["fine" if mode=="fine" else "coarse"]
        require(t["nominal_um"].shape==() and float(t["nominal_um"])==p and
                np.array_equal(t["offsets_um"],planes(mode)*p), "Unexpected depth convention")
        lo,hi = slab(mode)
        require(np.array_equal(t["input_slice"],[lo,hi]), "Unexpected model planes")
        used = t["support"]
        require(used.dtype==bool and np.array_equal(used,z[lo:hi].any(axis=0)), "Incorrect input support")
    return sid,mode,start.tolist(),used


def evaluate(root, sid, mode, start, size):
    full = layer_reference(sid,mode)["shape"]
    points,n = mesh_at(root,sid,mode)
    height,width = size
    y,x = [axis(a,b,c,d,mode) for a,b,c,d in zip(points.shape[:2],full[1:],start,size,strict=True)]
    ok = np.isfinite(points).all(axis=2)
    cells = ok[1:,1:] & ok[:-1,1:] & ok[1:,:-1] & ok[:-1,:-1]
    live = np.pad(cells,((0,1),(0,1)))[np.ix_(y.astype(int),x.astype(int))]
    first = np.full((height,width),-1,dtype="i2")
    last = first.copy()
    model = np.zeros_like(live,dtype="u1")
    full_flags = model.copy()
    for row in range(0,height,128):
        r,c = np.where(live[row:row+128])
        for begin in range(0,r.size,65536):
            part = slice(begin,begin+65536)
            a,b = r[part]+row,c[part]
            values = depths(coefficients(points,n,y[a],x[b]),mode)
            for dst,src in zip((first,last,model,full_flags),values,strict=True):
                dst[a,b] = src
    return dict(projected=live,first_plane=first,last_plane=last,
                model_flags=model,full_flags=full_flags)


def inspect(path, root):
    sid,mode,start,used = check_crop(path)
    limits = evaluate(root,sid,mode,start,used.shape)
    require(not (used & ~limits["projected"]).any(), "Signal outside the projected mesh")
    return dict(**limits,segment=sid,mode=mode,start_yx=start,offsets_um=planes(mode)*
                PITCH["fine" if mode=="fine" else "coarse"],input_slice=slab(mode),
                support=used,source_sha256=file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch",type=Path)
    parser.add_argument("--restored",type=Path,help="Defaults to restored/ beside the patch")
    parser.add_argument("--save",type=Path,help="New NPZ including first and last usable indices")
    args = parser.parse_args()
    if args.save and (args.save.exists() or args.save.suffix.lower()!=".npz"):
        parser.error("--save needs a new .npz")
    out = inspect(args.patch,args.restored or args.patch.parent/"restored")
    if args.save:
        publish(args.save,lambda f:np.savez_compressed(f,**out))
    print(out["segment"],out["mode"],"projected",int(out["projected"].sum()),
          "support",int(out["support"].sum()),
          "model warnings",int(np.count_nonzero(out["model_flags"])),
          "full-depth warnings",int(np.count_nonzero(out["full_flags"])))


if __name__=="__main__":
    main()
