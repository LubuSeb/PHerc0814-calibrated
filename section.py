"""Trace exactly the same mesh through a scanner XY section centered on the example."""
from pathlib import Path
import numpy as np
import imagecodecs
from oracle import chart_coordinates, linear_ct, require
from restore import write_json, sha


def section(dest, grid, offset, step, ct, pins):
    def world(y,x):
        rc = (np.column_stack((y,x))+offset)*step
        return chart_coordinates(rc,grid)[0]

    # Integer slice nearest the center of the whole 384 x 384 example.
    point = world([191.5],[191.5])[0]
    cx,cy,z = np.rint(point).astype(int).tolist()
    side = 224
    x0,y0 = cx-side//2,cy-side//2
    rr,cc = np.indices((side,side)).reshape(2,-1)
    xyz = np.column_stack((cc+x0,rr+y0,np.full(rr.shape,z)))
    codes,used = linear_ct(xyz,ct,pins,progress=0)
    require(np.array_equal(codes,codes.astype(np.uint8)), "Expected integer voxel samples")
    raster = codes.astype(np.uint8).reshape((side,side))
    data = imagecodecs.png_encode(raster)
    require(np.array_equal(imagecodecs.png_decode(data),raster), "XY PNG readback")
    with (dest/"xy.png").open("xb") as file:
        file.write(data)
    # Both preselected patches have Z increasing along each image column.
    # Check that assumption at each crossed knot row before solving for Z.
    x = np.arange(384,dtype=float)
    a = np.zeros_like(x)
    b = np.full_like(x,383.)
    h = np.arange(np.ceil(offset[0]*step),np.floor((383+offset[0])*step)+1)
    ys = np.r_[0,h/step-offset[0],383.]
    levels = np.stack([world(np.full_like(x,v),x)[:,2] for v in ys])
    require(np.all(np.diff(levels,axis=0)>0) and np.all((levels[0]<z) & (levels[-1]>z)),
            "Ambiguous cross section in this crop")
    for _ in range(26):
        mid = (a+b)/2
        below = world(mid,x)[:,2]<z
        a = np.where(below,mid,a)
        b = np.where(below,b,mid)
    row = (a+b)/2
    trace = world(row,x)
    require(np.max(np.abs(trace[:,2]-z))<1e-4, "Intersection failed")
    local = trace[:,:2]-[x0,y0]
    inside = np.all((local>=0)&(local<side),axis=1)
    require(inside.sum()>100 and np.all(np.diff(np.flatnonzero(inside))==1),
            "Expected one continuous in-frame trace")
    # Pixel centers, no half-pixel display offset included.
    note = dict(z=z,origin_xy=[x0,y0],center_xyz=point.tolist(),size=side,
                xy=local[inside].tolist(),surface_xy=np.c_[x[inside],row[inside]].tolist(),
                blocks=used,unit_um=2.399,ct_sha256=sha(data),
                note="Raw XY raster. Same unchanged bilinear mesh at this integer scan Z. No sheet identity inference.")
    write_json(dest/"xy.json",note)
    print("XY scan slice",z,"with",int(inside.sum()),"surface intersections")
