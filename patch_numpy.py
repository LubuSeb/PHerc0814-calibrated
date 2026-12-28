"""Independent NumPy reproduction of the fixed PHerc0814 level-zero linear tiles.
Only for corrected release meshes and the validated raw uint8 128^3 CT chunks.
Require the pinned decoded tile SHA-256 before accepting any output.

Numerical reference: ScrollPrize/villa at 54e1f07. Only the linear, untransformed
PHerc0814 recipe at L0 with unit slice step and flipped depth is implemented.
Keep float32 operations separate, in the order shown. The reference CPU sampler
uses -ffp-contract=off (vc_reader/cmake/NativeReader.cmake).
"""
import numpy as np

def _dot(v):
    x,y,z = np.moveaxis(v,-1,0)
    return (x*x+y*y+z*z)[...,None]

def _derivative(p, ok, axis):
    lo, hi = np.roll(ok,1,axis), np.roll(ok,-1,axis)
    lo.swapaxes(0,axis)[0] = hi.swapaxes(0,axis)[-1] = False
    a = np.where(lo[...,None],np.roll(p,1,axis),p)
    b = np.where(hi[...,None],np.roll(p,-1,axis),p)
    return (b-a)*np.where(lo&hi,np.float32(.5),np.float32(1))[...,None]

def _normals(p,ok):
    m = np.cross(_derivative(p,ok,1),_derivative(p,ok,0))
    with np.errstate(divide='ignore',invalid='ignore'):
        return m*(1/np.sqrt(_dot(m)))

def _axis(n, full, a, scale):
    if not (0<=a<full and a%128==0 and int(n/scale+.5)==full):
        raise ValueError('bad aligned tile or frame')
    # QuadSurface.cpp: float center, double raster math, float grid position.
    x0 = (a-(full-1)*.5+float(np.float32(n/(2*scale))))*scale
    x = np.float32(x0+np.arange(min(128,full-a))*scale)
    i = np.clip(np.floor(x).astype(np.int32),0,n-2)
    return i, x-i.astype(np.float32), (x>=0)&(x<=n-1)

def geometry(xyz, pitch, full_hw, start_yx):
    """XYZ vertices as original float32. Pitches 2.399 or 9.362 micrometers."""
    step = float(np.float32(pitch/187.24))
    p = np.asarray(xyz,dtype=np.float32)
    ok = (p[...,0]!=-1)&np.isfinite(p).all(axis=2)
    (i,v,yi),(j,u,xi) = [_axis(n,m,a,step) for n,m,a in zip(p.shape[:2],full_hw,start_yx,strict=True)]
    y,x = np.ix_(i,j)
    def quad(a):
        return a[y,x], a[y,x+1], a[y+1,x], a[y+1,x+1]
    u,v = u[None,:,None],v[:,None,None]
    def blend(a,b,c,d):
        return (a*(1-u)+b*u)*(1-v)+(c*(1-u)+d*u)*v
    a,b,c,d = quad(p)
    pos = blend(a,b,c,d)
    live = yi[:,None]&xi[None,:]&np.logical_and.reduce(quad(ok))
    r,s = np.array(live.shape)//2
    ref = pos[r,s].copy() if live[r,s] else np.zeros(3,np.float32)
    # vc_reader/src/cpp/grid/grid.cpp and grid/points.hpp. Normalize at
    # vertices, blend, substitute the patch normal if necessary, normalize again.
    m = blend(*quad(_normals(p,ok)))
    fallback = np.cross((b-a)*(1-v)+(d-c)*v,(c-a)*(1-u)+(d-b)*u)
    need = ~(np.isfinite(m).all(axis=2,keepdims=True)&(_dot(m)>0))
    m = np.where(need, fallback, m)
    with np.errstate(divide='ignore',invalid='ignore'):
        m = m*(1/np.abs(m).max(axis=2,keepdims=True))
        m = m*(1/np.sqrt(_dot(m)))
    live &= np.isfinite(m).all(axis=2)
    if pos.dtype!=np.float32 or m.dtype!=np.float32: raise ValueError('float promotion')
    return pos[live],m[live],ref,live

def _coords(p, n, ref, offset):
    # grid/level_map.hpp: index relative to the center of this actual tile.
    at = p + n*offset
    c = (at-ref)+(ref-np.floor(ref))
    low = np.floor(c)
    return low.astype(np.int32)+np.floor(ref).astype(np.int32), c-low

def plan(geom,depth):
    """Bound each normal ray by its two endpoints, including trilinear neighbors."""
    p,n,ref,live = geom
    if not live.any(): return []
    if depth not in (28,29,109): raise ValueError('unsupported depth')
    radius = np.float32((depth-1)/2)
    a,fa = _coords(p,n,ref,radius)
    b,fb = _coords(p,n,ref,-radius)
    lo = np.minimum(a,b)//128
    hi = np.maximum(a+(fa>0),b+(fb>0))//128
    if np.any(hi-lo>1) or np.any(lo<0): raise ValueError('unexpected span')
    # Ten bits per chunk index for these two pinned scans.
    if np.any(hi>=1024): raise ValueError('unexpected coordinates')
    x,y,z=lo.T
    i,j,k=hi.T
    codes = np.concatenate([((c<<20)+(b<<10)+a) for c in (z,k) for b in (y,j) for a in (x,i)])
    return [(v>>20,(v>>10)&1023,v&1023) for v in np.unique(codes).tolist()]

def compute(geom, depth, keys, read):
    """read((z,y,x)) returns a pinned 2 MiB raw chunk. Return the decoded D,H,W tile."""
    p,n,ref,live = geom
    out = np.zeros((depth,*live.shape),np.uint8)
    if not live.any(): return out
    wanted = plan(geom,depth)
    if not set(wanted).issubset(keys): raise ValueError('missing chunk')
    radius = np.float32((depth-1)/2)
    a, _ = _coords(p, n, ref, radius)
    b, _ = _coords(p, n, ref,-radius)
    lo = np.minimum(a,b).min(axis=0)[::-1]
    hi = np.maximum(a,b).max(axis=0)[::-1]+2
    # A small voxel box avoids a sparse chunk lookup for each interpolation term.
    # The conservative geometry bound over every released tile is under 18 MB.
    if np.prod(hi-lo,dtype=np.int64)>32*1024**2: raise ValueError('unexpected voxel box')
    raw = np.zeros(hi-lo,np.uint8)
    for key in wanted:
        source=read(key)
        if len(source)!=128**3: raise ValueError('wrong source bytes')
        start = np.array(key,np.int32)*128
        first = np.maximum(lo,start)
        last = np.minimum(hi,start+128)
        def ranges(origin):
            return tuple(map(slice,first-origin,last-origin))
        raw[ranges(lo)] = np.frombuffer(source,np.uint8).reshape((128,)*3)[ranges(start)]
    dz,dy,_ = raw.strides
    raw = raw.ravel()
    target = np.empty((depth,len(p)),np.uint8)
    p,n = p.T.copy()[:,None,:],n.T.copy()[:,None,:]
    ref = ref[:,None,None]
    for j in range(0,depth,4):
        off = radius-np.arange(j,min(depth,j+4),dtype=np.float32)
        at,(x,y,z) = _coords(p,n,ref,off[:,None])
        linear = (at[2]-lo[0])*dz + (at[1]-lo[1])*dy + at[0]-lo[2]
        # sampling_math.hpp: multiply weights Z then Y then X. Sum the
        # eight products with Z changing fastest. Finally round ties to even.
        a = np.zeros_like(x)
        for dx,wx in [(0,1-x),(1,x)]:
            for yy,wy in [(0,1-y),(dy,y)]:
                for zz,wz in [(0,1-z),(dz,z)]:
                    a += (wz*wy*wx)*raw[linear+(zz+yy+dx)]
        if a.dtype!=np.float32: raise ValueError('float promotion')
        target[j:j+len(off)] = np.rint(a).astype(np.uint8)
    out[:,live] = target
    return out


def sample(ct, restored, kind, p, files, crop):
    from canonical import file_hash
    from coordinates import grid_at
    from stackcheck import require, sha

    xyz = grid_at(restored, p["segment"], kind)
    y,x = p["native_start_yx"]
    depth,h,w = p["full_zyx"]
    consumed = set()

    def read(key):
        name = "0/%d/%d/%d" % key
        require(name in files, f"Unplanned source block {name}")
        blob = (ct/name).read_bytes()
        require(len(blob)==128**3 and sha(blob)==files[name], f"Wrong source block {name}")
        consumed.add(name)
        return blob

    for r,c in list(crop.todo):
        geom = geometry(xyz,p["pitch_um"],(h,w),(r+y,c+x))
        keys = plan(geom,depth)
        tile = compute(geom,depth,keys,read)
        crop.visit(r,c,tile)
    return dict(numpy=np.__version__,program=file_hash(__file__),used_blocks=sorted(consumed))
