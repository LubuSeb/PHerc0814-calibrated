"""Locate the calibrated plane 14 surface in a measured XY section for each broad view."""
import json
import numpy as np
from oracle import chart_coordinates
from restore import sha
from stackcheck import require

def slope_bound(grid, origin, n, z, depth, sign):
    """Certify monotonicity on every chart cell that could meet this XY plane."""
    low = np.asarray(origin)//20
    high = (np.asarray(origin)+n-1)//20+1
    shape = high-low+1
    uv = np.indices(shape).reshape(2,-1).T+low
    p,v = chart_coordinates(uv,grid)
    v = v.reshape(*shape,3)
    h = p[:,2].reshape(*shape)
    h4 = np.stack([h[:-1,:-1],h[:-1,1:],h[1:,:-1],h[1:,1:]])
    # The bilinear surface lies inside the four-corner envelope. The normal
    # displacement can shift Z by at most the absolute plane offset.
    possible = (h4.min(0)<=z+depth+1e-6)&(h4.max(0)>=z-depth-1e-6)
    require(possible.any(), "No chart intersection")
    rise = sign*(h4[2:]-h4[:2])
    normals = np.stack([v[:-1,:-1],v[:-1,1:],v[1:,:-1],v[1:,1:]])[:,possible]
    # At fixed horizontal coordinate, the vector before normalization
    # is linear in row. Bound its norm below by projection onto corner 0.
    norm_min = (normals*normals[0]).sum(-1).min(0)
    require(np.all(norm_min>0), "Cannot bound direction in a crossing cell")
    deriv = np.linalg.norm(normals[2:]-normals[:2],axis=2).max(0)
    bound = (rise[:,possible].min(0) - depth*deriv/norm_min)/20
    require(bound.min()>1e-6, "Uncertified Z crossing")
    return float(bound.min())


def crossing(grid, origin, n, width, plane=14):
    """Trace the rendered physical surface where it crosses one fixed scanner Z.

    Check each possible crossing, allowing turns elsewhere in this chart.
    Require all columns to cross, with a single contiguous run in the XY crop.
    """
    def xyz(row, col):
        uv = (np.column_stack((row,col))+origin+.5)/20
        center, unit = chart_coordinates(uv,grid)
        return center - (plane-13.5)*unit

    c = (n-1)*.5
    mid = xyz([c],[c])[0]
    cx,cy,z = np.rint(mid).astype(int).tolist()
    x0,y0 = cx-width//2,cy-width//2
    ix = np.arange(n)
    low = np.zeros(n)
    high = np.full(n,n-1.)
    sign = np.sign(xyz(high,ix)[:,2]-xyz(low,ix)[:,2])
    require(np.all(sign==sign[0]) and sign[0]!=0, "Inconsistent Z direction")
    require(np.all(sign*(xyz(low,ix)[:,2]-z)<0) and np.all(sign*(xyz(high,ix)[:,2]-z)>0),
            "This XY plane does not cross the full raster")
    bound = slope_bound(grid,origin,n,z,abs(plane-13.5),float(sign[0]))
    slope = np.inf
    turns = 0
    changes = np.zeros(n,int)
    for start in range(0,n-1,128):
        r = np.arange(start,min(start+129,n))
        zz = xyz(np.repeat(r,n),np.tile(ix,len(r)))[:,2].reshape(-1,n)
        steps = sign*np.diff(zz,axis=0)
        changes += np.count_nonzero(np.diff(zz<z,axis=0),axis=0)
        turns += int((steps<=0).sum())
        slope = min(slope,float(steps.min()))
    require(np.all(changes==1), "Ambiguous Z intersection")
    for _ in range(26):
        avg = (low+high)*.5
        below = sign*(xyz(avg,ix)[:,2]-z) < 0
        low = np.where(below,avg,low)
        high = np.where(below,high,avg)
    row = (low+high)/2
    trace = xyz(row,ix)
    residual = float(np.max(np.abs(trace[:,2]-z)))
    require(residual<1e-4, "Intersection failed")
    local = trace[:,:2]-[x0,y0]
    hit = np.all((local>=0)&(local<width),axis=1)
    require(hit.sum()>=width//2 and np.all(np.diff(np.flatnonzero(hit))==1), "Trace outside XY crop")
    return dict(z=z,plane=plane,size=width,origin_xy=[x0,y0],center_xyz=mid.tolist(),
                xy=local[hit].tolist(),surface_xy=np.c_[ix[hit],row[hit]].tolist(),unit_um=9.362,
                max_z_residual=residual,min_sampled_z_step=slope,turning_steps=turns,
                min_crossing_z_step=bound,
                note="Raw XY pixels. Intersections use the rendered plane 14, half a step along the flipped normal. "
                     "The same chart was used before and after. No check of sheet identity.")


def needed(section):
    x,y = section["origin_xy"]
    z,a = section["z"],section["size"]
    return {f"0/{z//128}/{j}/{i}" for i in range(x//128,(x+a-1)//128+1)
            for j in range(y//128,(y+a-1)//128+1)}


def sample(cut, ct, pins):
    """Copy measured integer samples directly, with no interpolation or extrapolation."""
    body = (ct/"0/.zarray").read_bytes()
    require(sha(body)==pins["0/.zarray"],"CT header failed verification")
    info = json.loads(body)
    require(info["chunks"]==[128]*3 and info["order"]=="C" and info["dtype"]=="|u1"
            and info["compressor"] is None and not info["filters"] and info["dimension_separator"]=="/",
            "Wrong scan storage")
    x0,y0 = cut["origin_xy"]
    z,width = cut["z"], cut["size"]
    h,w = info["shape"][-2:]
    require(0<=z<info["shape"][0] and 0<=x0<=w-width and 0<=y0<=h-width, "Out of bounds")
    out = np.empty((width,width),np.uint8)
    coverage = np.zeros_like(out)
    for k in sorted(needed(cut)):
        block = (ct/k).read_bytes()
        require(sha(block)==pins[k], f"Changed scanner data at {k}")
        raw = np.frombuffer(block,np.uint8).reshape((128,128,128))
        y,x = (int(t)*128 for t in k.split("/")[-2:])
        sy,sx = max(y0,y),max(x0,x)
        ey,ex = min(y0+width,y+128),min(x0+width,x+128)
        roi = np.s_[sy-y0:ey-y0,sx-x0:ex-x0]
        out[roi] = raw[z%128,sy-y:ey-y,sx-x:ex-x]
        coverage[roi] += 1
    require(np.all(coverage==1),"Incomplete XY section")
    return out
