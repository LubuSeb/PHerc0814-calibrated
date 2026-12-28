"""Replay a conservative separation check from the two dated sets of 19 XYZ fields.

Each complete bilinear patch lies inside its four-corner convex hull. A pixel
footprint touches a set of half-knot cells, allowing for projection rounding.
Verify each one against every complete comparison patch. Disjoint enclosing
balls remove remote pairs. A positive gap along ANY unit vector is a lower
bound on Euclidean distance. Refine undecided pairs by exact subdivision.
No projected model values, CT samples or saved spatial trees are needed.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import time
from urllib.request import urlopen

from context import detect, normals
from restore import ROOT, sha, verified_manifest
from windows import HERE, MASKS, Plan, publish
import numpy as np
from scipy.spatial import cKDTree
import tifffile

PITCH = 2.399
SPACING = 187.24
P = float(np.float32(PITCH / SPACING))
PIN = "4f2e4585007f6424e723b49f1c95a7d0048e5c68703449750b1a5de98dd1b6ff"
MINIMUM_UM = 100.05
LIMIT = MINIMUM_UM / PITCH
PAD = 1e-5
FP_GUARD = 0.001
FILES = ("x.tif", "y.tif", "z.tif", "meta.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_grid(root, info):
    directory = (root / info["xyz"]).resolve(strict=True)
    require(directory.is_relative_to(root), "Bad mesh location")
    require(set(info["files"]) == set(FILES), "Missing mesh files")
    for filename, code in info["files"].items():
        require(digest(directory / filename) == code, filename)
    xyz = np.stack([tifffile.imread(directory / f, maxworkers=1) for f in FILES[:3]], -1)
    if "shape" in info:
        require(xyz.shape == tuple(info["shape"]), "Unexpected mesh shape")
    require(xyz.ndim == 3 and xyz.shape[-1] == 3 and xyz.dtype == np.float32, "Invalid mesh")
    valid = np.isfinite(xyz).all(-1) & (xyz[..., 0] != -1)
    require(np.array_equal(valid, np.all(xyz >= 0, -1) & np.isfinite(xyz).all(-1)), "Validity mismatch")
    cells = valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:] & valid[:-1, :-1]
    require(cells.any(), "No cells")
    return xyz, cells


def norm(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def at(xyz, y, x):
    return np.stack((xyz[y, x], xyz[y, x+1], xyz[y+1, x], xyz[y+1, x+1]), axis=1).astype(float)


def half_cells(xyz, complete, rect):
    shape = np.array(xyz.shape[:2], dtype=int)
    pitch = float(np.float32(PITCH / SPACING))
    canvas = np.floor(shape / pitch + .5).astype(int)
    touched = np.zeros(2 * (shape - 1), dtype=bool)
    low, high = rect[:, ::2], rect[:, 1::2]
    require(np.all((low >= 0) & (low < high) & (high <= canvas)), "Rectangle outside image")
    # Corner positions in the doubled grid, rounded outwards at exact ties.
    # The renderer rounds its stored surface center to single precision.
    center = (shape/(2*pitch)).astype(np.float32).astype(float)
    q0 = np.ceil((2 * (low + center) - canvas - 2*FP_GUARD) * pitch).astype(int) - 1
    q1 = np.floor((2 * (high + center) - canvas + 2*FP_GUARD) * pitch).astype(int)
    require(np.all((q0 >= 0) & (q1 < touched.shape)), "Partial surface at boundary")
    for (r, c), (i, j) in zip(q0, q1):
        touched[r:i+1, c:j+1] = True
    y, x = np.where(touched)
    require(np.all(complete[y//2, x//2]), "Invalid cell")
    q = at(xyz, y//2, x//2)
    sub = []
    for dr, dc in itertools.product((0, 1), repeat=2):
        v = (y % 2 + dr)[:, None] * .5
        u = (x % 2 + dc)[:, None] * .5
        sub.append((1-v) * ((1-u)*q[:, 0] + u*q[:, 1]) + v * ((1-u)*q[:, 2] + u*q[:, 3]))
    return np.stack(sub, 1), np.stack((y, x), 1)


def balls(q):
    p = q.mean(1)
    return p, norm(q-p[:, None]).max(1)


def separated(a, b):
    # For a proposed axis the extremes of the bilinear interpolation occur at corners.
    v = b.mean(1) - a.mean(1)
    def gap(axis):
        axis = np.where((axis*v).sum(1, keepdims=True) < 0, -axis, axis)
        lo = np.einsum("ijk,ik->ij", b, axis).min(1)
        hi = np.einsum("ijk,ik->ij", a, axis).max(1)
        return lo-hi > (LIMIT+PAD)*norm(axis) + PAD
    def normal(q):
        return np.cross(q[:, 3]-q[:, 0], q[:, 2]-q[:, 1])
    return gap(v) | gap(normal(a)) | gap(normal(b))


def split(q):
    a, b, c, d = (q[:, i] for i in range(4))
    p, r, s, t = (a+b)/2, (a+c)/2, (b+d)/2, (c+d)/2
    m = (p+t)/2
    return np.concatenate([np.stack(k, 1) for k in ((a,p,r,m), (p,b,m,s), (r,m,c,t), (m,s,t,d))])


def narrow(a, b, index, stages, unresolved, depth=0):
    stages[depth] += len(a)
    x = ~separated(a, b)
    if not x.any():
        return
    a, b, index = a[x], b[x], index[x]
    if depth >= 12:
        unresolved.update(index.tolist())
        return
    # If two centers are already close, record the parent for exclusion.
    close = norm(a.mean(1)-b.mean(1)) <= LIMIT+PAD
    if np.any(close):
        unresolved.update(index[close].tolist())
        a, b, index = a[~close], b[~close], index[~close]
    if not len(index):
        return
    if depth % 2:
        a, b = split(a), np.tile(b, (4,1,1))
    else:
        a, b = np.tile(a, (4,1,1)), split(b)
    narrow(a, b, np.tile(index, 4), stages, unresolved, depth+1)


class Target:
    def __init__(self, xyz, good, rect):
        self.q, self.index = half_cells(xyz, good, rect)
        self.center, self.radius = balls(self.q)
        self.tree = cKDTree(self.center)
        self.unsure = set()

    def compare(self, xyz, complete):
        stages = np.zeros(13, dtype=np.int64)
        vertices = 0
        # AABB rejection before the radius test. The query searches the
        # frozen target cells, one comparison band at a time.
        lo = self.q.min((0,1)) - LIMIT - PAD
        hi = self.q.max((0,1)) + LIMIT + PAD
        unresolved = set()
        for row in range(0, complete.shape[0], 24):
            y, x = np.where(complete[row:row+24])
            vertices += len(y)
            b = at(xyz, y+row, x)
            b = b[np.all((b.max(1) >= lo) & (b.min(1) <= hi), axis=1)]
            if not len(b):
                continue
            c, r = balls(b)
            for offset in range(0, len(c), 800):
                sl = slice(offset, offset+800)
                hits = self.tree.query_ball_point(c[sl], r[sl]+self.radius.max()+LIMIT+PAD,
                                                  eps=0, workers=1, return_sorted=True)
                ns = np.fromiter((len(z) for z in hits), int, count=len(hits))
                if not ns.any():
                    continue
                i = np.concatenate(hits).astype(int)
                j = offset + np.repeat(np.arange(len(ns)), ns)
                near = norm(self.center[i]-c[j]) <= LIMIT+PAD+self.radius[i]+r[j]
                i, j = i[near], j[near]
                if not len(i):
                    continue
                narrow(self.q[i], b[j], i, stages, unresolved)
        require(vertices == int(complete.sum()), "Incomplete sweep")
        self.unsure.update(unresolved)
        return dict(compared=vertices, pairs=np.trim_zeros(stages, "b").tolist(), uncertain=len(unresolved))


def registration(n):
    n = np.asarray(n)
    shape = np.floor(n/P+.5).astype(int)
    origin = np.asarray(n/(2*P),np.float32).astype(float)-(shape-1)*.5
    return shape, origin


def spans(shape, origin, lo, hi):
    # Closed pixel footprints intersecting closed half-knot cells, padded at both sides.
    start = np.ceil((lo-.5-FP_GUARD+origin)*2*P).astype(int)-1
    end = np.floor((hi-.5+FP_GUARD+origin)*2*P).astype(int)
    require(np.all(lo >= 0) and np.all(hi <= shape) and np.all(lo < hi), "bad span")
    return start, end


def axis_starts(length):
    return sorted(set(range(0, length-255, 128)) | {int(length)-256})


def area(grid, origin, flags, cores, level):
    # Integrate each included pixel's footprint as subrectangles on the actual
    # bilinear surface. The Jacobian norm is convex, hence bounded in average
    # by its value at the midpoint and the mean of the four corner values.
    total = np.zeros(3)
    quantity = 0
    for j in range(0,len(cores),16):
        ix, y, x = np.where((flags[j:j+16] & level) == level)
        count = len(ix)
        if not count:
            continue
        quantity += count
        points = np.column_stack((y,x))+cores[j+ix]
        start=(points-.5+origin)*P
        stop=(points+.5+origin)*P
        a = np.floor(start).astype(int)
        b = np.ceil(stop).astype(int)
        require(np.all(b-a <= 2), "unexpected pitch")
        for r, c in ((0,0),(0,1),(1,0),(1,1)):
            q = a+[r,c]
            ok = np.all(q < b, axis=1)
            lo = np.maximum(0, start[ok]-q[ok])
            hi = np.minimum(1, stop[ok]-q[ok])
            weight = np.prod(hi-lo,axis=1)
            cell = q[ok]
            pairs, index = np.unique(cell[:,0]*grid.shape[1]+cell[:,1], return_inverse=True)
            index = index.ravel()
            i,k = np.divmod(pairs,grid.shape[1])
            v=grid[i,k]
            u=grid[i,k+1]-v
            w=grid[i+1,k]-v
            e=(grid[i+1,k+1]-v)-u-w
            z0,z1,z2=np.cross(u,w)[index],np.cross(u,e)[index],np.cross(e,w)[index]
            def jacobian(y,x):
                return np.linalg.norm(z0 + z1*x[:,None] + z2*y[:,None], axis=1)
            down=jacobian(*((lo+hi)*.5).T)
            up=sum(jacobian(y,x) for y in (lo[:,0],hi[:,0]) for x in (lo[:,1],hi[:,1]))*.25
            total += [weight.sum(),np.sum(weight*down),np.sum(weight*up)]
    require(abs(total[0] - quantity*P**2) < 1e-6 and total[2] >= total[1], "area error")
    scale=(PITCH/1000)**2
    return dict(pixels=quantity,lower_mm2=total[1]*scale,upper_mm2=total[2]*scale,nominal_mm2=quantity*scale)


def load_pins():
    raw = (HERE / "surfaces.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == PIN, "Wrong surface references")
    data = json.loads(raw)
    a, b = data["snapshots"]["archive"], data["snapshots"]["revised"]
    require(len(a) == 19 and a.keys() == b.keys(), "Missing comparison charts")
    require(len(set(a.values()) | set(b.values())) == len(data["paths"]) == 31, "Incomplete lists")
    for seg in MASKS:
        ref = verified_manifest()[seg]["meshes"]["fine"]
        require(a[seg] == b[seg] == ref["key"] and data["paths"][a[seg]]["files"] == ref["sha256"],
                "Unexpected target")
    return data


def locate(args, key, spec):
    for root in args.mirror:
        if all((root / key / name).is_file() for name in FILES):
            return root.resolve(strict=True)
    if args.cache is None:
        raise FileNotFoundError(key)
    root = args.cache
    for name in FILES:
        target = root / key / name
        if not target.is_file():
            if not args.fetch:
                raise FileNotFoundError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(4):
                try:
                    with urlopen(ROOT + key + "/" + name, timeout=120) as response:
                        raw = response.read(128 * 1024**2 + 1)
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            require(sha(raw) == spec["files"][name], "Upstream changed at " + key + "/" + name)
            publish(target, lambda stream: stream.write(raw))
    return root.resolve(strict=True)


def rectangles(plan, dims):
    """Expand the public selection into disjoint runs, ignoring all exclusion bits."""
    canvas, origin = registration(dims)
    require(np.array_equal(plan.offset, origin) and np.array_equal(plan.canvas, canvas)
            and np.array_equal(plan.knots, dims), "Grid registration")
    active = np.zeros(canvas, dtype=bool)
    for (r,c), block in zip(plan.cores, plan.flags):
        require((block & 1).any() and not active[r:r+128,c:c+128].any(), "Empty or repeated core")
        active[r:r+128,c:c+128] = (block & 1) != 0
    expected = [[r,c] for r in axis_starts(canvas[0]) for c in axis_starts(canvas[1])
                if active[r:r+256,c:c+256].any()]
    require(np.array_equal(expected, plan.starts), "Missing contributor")
    runs = []
    for r in np.flatnonzero(active.any(axis=1)):
        change = np.diff(np.pad(active[r].astype("i1"), (1,1)))
        for x, u in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
            runs.append((r, r+1, x, u))
    rect = np.asarray(runs, np.int64)
    require(np.sum(rect[:,3]-rect[:,2]) == active.sum(), "Run coverage")
    return rect


def failed_windows(plan, raw, complete):
    grid = raw.copy()
    grid[grid[...,0] == -1] = np.nan
    axes = [((np.arange(n)+offset)*P).astype(np.float32).astype(int)
            for n,offset in zip(plan.canvas,plan.offset)]
    boxes, used = [], np.zeros_like(complete)
    for r,c in plan.starts:
        rect = (slice(axes[0][r],axes[0][r+255]+1), slice(axes[1][c],axes[1][c+255]+1))
        require(all(0 <= sl.start < sl.stop <= n for sl,n in zip(rect,complete.shape)),
                "Context reaches outside the grid")
        used[rect] = True
        boxes.append(rect)
    require(np.all(complete[used]), "Invalid context cell")
    y,x = np.where(used)
    n = at(normals(grid),y,x)
    a,b,c,d = at(grid,y,x).transpose(1,0,2)
    # The unnormalized patch normal is affine in v,u. The interpolated
    # vertex normal is bilinear. Test every pair of corner vectors.
    t = np.stack([np.cross(u,v) for u in (b-a,d-c) for v in (c-a,d-b)], 1)
    align = np.einsum("ijk,ilk->ijl", n, t/norm(t)[...,None]).min(axis=(1,2))
    require(np.isfinite(align).all(), "Undefined normal")
    bad = np.zeros_like(complete)
    bad[used] = align <= 0
    rejected = np.array([bad[rect].any() for rect in boxes])
    return rejected, np.argwhere(bad).tolist()


def check_mask(plan, raw, complete, excluded, root, key, slab):
    # Recompute the revised mask on the entire canvas. Restrict results to
    # the fixed selection only after applying both geometric filters.
    available = np.full(plan.canvas, 7, np.uint8)
    for cell in excluded:
        lo = np.asarray(cell)*.5/P - plan.offset - .5 - FP_GUARD
        hi = (np.asarray(cell)+1)*.5/P - plan.offset + .5 + FP_GUARD
        y,x = np.maximum(0,np.ceil(lo).astype(int))
        v,u = np.floor(hi).astype(int)+1
        available[y:v,x:u] &= 5
    veto, cells = failed_windows(plan,raw,complete)
    for y,x in plan.starts[veto]:
        available[y:y+256,x:x+256] &= 3
    flags = np.stack([available[r:r+128,c:c+128] for r,c in plan.cores])
    flags[(plan.flags & 1)==0] = 0
    require(np.array_equal(flags,plan.flags), "Reconstructed exclusions differ")
    # Recheck the retained pixel footprints against the unresolved cells.
    blocked = np.zeros(2*np.asarray(complete.shape), bool)
    if excluded:
        blocked[tuple(np.asarray(excluded).T)] = True
    for i in range(0,len(flags),48):
        ix,y,x = np.where(flags[i:i+48] & 2)
        q = plan.cores[i+ix]+np.column_stack((y,x))
        lo,hi = spans(plan.canvas,plan.offset,q,q+1)
        require(np.all(hi-lo<=1), "Subcell transform")
        for r in (lo[:,0],hi[:,0]):
            for c in (lo[:,1],hi[:,1]):
                require(not blocked[r,c].any() and complete[r//2,c//2].all(), "Invalid footprint")
    result = dict(mask=MASKS[plan.segment], flags_sha256=sha(flags.tobytes()),
                  contributors=len(plan.starts), orientation_exclusions=cells,
                  rejected_windows=plan.starts[veto].tolist())
    def measure(f, required):
        return area(raw.astype(float),plan.offset,f,plan.cores,required)
    result["selected"] = measure(flags, 1)
    result["strict"] = measure(flags, 7)
    if slab:
        failed, bad, count = detect(plan, root/key)
        keep = flags.copy()
        discard = np.zeros(len(plan.starts), bool)
        discard[list(failed)] = True
        keep[discard[plan.ids].any(axis=1)] = 0
        result["sensitivity"] = dict(checked=int(count), suspect=len(bad), bad_centers=sha(bad.tobytes()),
                                     retained=measure(keep,7))
    return result


def verify(args):
    manifest = load_pins()
    books = manifest["snapshots"]
    ref = books["archive"]
    positions, plans, targets, reports = {}, {}, {}, {}
    for seg in MASKS:
        key = ref[seg]
        entry = manifest["paths"][key]
        root = locate(args,key,entry)
        grid,good = read_grid(root,dict(xyz=key,**entry))
        plan = Plan(seg)
        targets[seg] = Target(grid,good,rectangles(plan,grid.shape[:2]))
        positions[seg] = (grid,good,root,key)
        plans[seg] = plan
        reports[seg] = dict(half_cells=len(targets[seg].q), comparisons={})
    tested = {}
    start = time.monotonic()
    for era,book in books.items():
        failures = {s:set() for s in plans}
        for target in targets.values():
            target.unsure.clear()
        for identifier,key in sorted(book.items()):
            if key not in tested:
                entry = manifest["paths"][key]
                root = locate(args,key,entry)
                grid,good = read_grid(root,dict(xyz=key,**entry))
                tested[key] = {}
                for seg,target in targets.items():
                    if identifier != seg:
                        target.unsure.clear()
                        log = target.compare(grid,good)
                        tested[key][seg] = (log,set(target.unsure))
                print(era,identifier,int(good.sum()),"cells",round(time.monotonic()-start,1),"s",flush=True)
                del grid,good
            for seg,(log,ids) in tested[key].items():
                reports[seg]["comparisons"].setdefault(era,{})[identifier] = log
                failures[seg].update(ids)
        for seg,target in targets.items():
            require(set(reports[seg]["comparisons"][era]) == set(book)-{seg}, "Missing comparison")
            missing = target.index[sorted(failures[seg])].tolist()
            if era == "archive":
                require(not missing, "Selected footprint failed archive separation")
            else:
                reports[seg]["unresolved_revised_yx"] = missing
    for seg,plan in plans.items():
        raw,complete,root,key = positions[seg]
        reports[seg].update(check_mask(plan,raw,complete,reports[seg]["unresolved_revised_yx"],
                                       root,key,args.slab))
        print(seg, reports[seg]["selected"], reports[seg]["strict"],
              reports[seg].get("sensitivity",""), flush=True)
    return dict(code=digest(__file__), surfaces=PIN, pitch_um=PITCH, threshold_um=MINIMUM_UM,
                guard_px=FP_GUARD, targets=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, action="append", default=[], help="Local copy of S3 keys")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing mesh inputs to --cache")
    parser.add_argument("--slab", action="store_true", help="Also test orientation across the model slab")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.fetch or args.cache is not None, "Use --cache with --fetch")
    require(not args.output.exists(), "Use a fresh output")
    result = verify(args)
    publish(args.output,lambda f: f.write((json.dumps(result,indent=2,allow_nan=False)+"\n").encode()))


if __name__ == "__main__":
    main()
