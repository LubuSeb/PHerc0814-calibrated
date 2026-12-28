"""Post hoc DCT checks on the 13 separated PHerc0814 fields, using the
published_fields visit callback. Both placements use the original fits.
Offline only. The optional smooth-field control also needs the March mesh.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

import detail
import published_fields as study
from preview import bring
from restore import verified_manifest, write_json
from sensitivity import crop
from windows import require

ARCHIVE = ("linear", "keys", "cubic", "lanczos4")
SHIFTS = {"01": (0,-2), "02": (1,-2), "04": (0,-2), "05": (0,-2), "06": (0,-1),
          "07": (0,-2), "08": (0,-1), "09": (0,0), "10": (0,0), "14": (0,-1),
          "16": (0,-2), "17": (1,-2), "22": (0,-2)}


def band(image):
    """Last two axes. One signed coefficient per orthonormal DCT-II mode."""
    h, w = image.shape[-2:]
    i, j = np.ogrid[:h, :w]
    u, v = i/(2*h), j/(2*w)
    keep = (np.maximum(u, v) >= 12/64) & (np.hypot(u, v) <= .29)
    # Half-sample Hann moves DCT indices by at most two on each axis.
    # This extra guard matters on short rectangles, never on a 384 square.
    keep &= (i > int(.32*h)+2) | (j > int(.32*w)+2)
    taper = np.sin((i+.5)*np.pi/h)**2 * np.sin((j+.5)*np.pi/w)**2
    z = fft.dctn(image*taper, type=2, axes=(-2,-1), norm="ortho", workers=1)
    return z[..., keep]


def compare(coeff):
    a, *old, b = coeff
    values = {k: detail.cosine(v, b) for k,v in zip(ARCHIVE, old)}
    fresh, best = detail.cosine(a, b), max(values.values())
    return dict(fresh=fresh, best=best, delta=fresh-best, **values)


def residual(images, a):
    """Erase one global linear span per field. No May intensities enter."""
    cols = [band(crop(images[k], d)) for k in ARCHIVE
            for d in product((-1,0,1), repeat=2)]
    x = np.column_stack(cols)
    lengths = np.linalg.norm(x, axis=0)
    x /= np.where(lengths > 0, lengths, 1)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    q = u[:, s > s[0]*1.e-10]
    return a - q @ (q.T @ a)


def cells(first, second, shift):
    """Contiguous runs inside one cell on each grid, in central-crop coordinates."""
    parts = []
    for j,d in enumerate(shift):
        knots = np.floor([first[128:512,j], second[128+d:512+d,j]])
        edges = np.r_[0, np.flatnonzero(np.any(np.diff(knots), axis=0))+1, 384]
        parts.append([slice(i,k) for i,k in zip(edges, edges[1:]) if k-i >= 22])
    return list(product(*parts))


def smooth(image, cutoff):
    # A 32-pixel halo around the scored square. Keep only low modes on both axes.
    c = fft.dctn(image[96:544,96:544].astype(float), type=2, norm="ortho", workers=1)
    end = int(2*448*cutoff)+1
    c[end:] = 0
    c[:,end:] = 0
    return fft.idctn(c, type=2, norm="ortho", workers=1)


def remap(points, latent):
    """Project eight CT neighbors onto the local tangent, then mix trilinearly."""
    p = points[1:-1,1:-1]
    dy = (points[2:,1:-1]-points[:-2,1:-1])*.5
    dx = (points[1:-1,2:]-points[1:-1,:-2])*.5

    def dot(u,v):
        return (u*v).sum(-1, keepdims=True)

    a, b, d = dot(dy,dy), dot(dy,dx), dot(dx,dx)
    det = a*d-b*b
    require(det.min() > 1.e-12, "Degenerate chart tangent")
    row, col = (dy*d-dx*b)/det, (dx*a-dy*b)/det
    base = np.indices(p.shape[:2], dtype=float)+32
    splines = [ndimage.spline_filter(z, order=3, mode="mirror") for z in latent]
    out = np.zeros((len(latent), *p.shape[:2]))
    for corner in product((0,1), repeat=3):
        vec = corner - (p % 1)
        delta = np.stack((dot(vec,row)[...,0], dot(vec,col)[...,0]))
        require(abs(delta).max() < 29, "Insufficient smooth-field halo")
        weight = np.prod(1-abs(vec), axis=-1)
        for k,z in enumerate(splines):
            out[k] += weight*ndimage.map_coordinates(
                z, base+delta, order=3, mode="mirror", prefilter=False)
    return out


def place(grid, knots, shift, may=False):
    y,x = [knots[127+d:513+d,j] for j,d in enumerate(shift)]
    rc = np.stack(np.meshgrid(y,x,indexing="ij"), -1).reshape(-1,2)
    p = detail.chart_coordinates(rc,grid)[0].reshape(386,386,3)
    return (p-.5)/2 if may else p


class Spectrum:
    def __init__(self, remap_cache=None, *, fetch=False):
        self.lock, self.case, _ = study.load()
        require(list(SHIFTS) == self.lock["controls"]["spaced"], "Changed field set")
        self.rows = {}
        self.grids = None
        if remap_cache is not None:
            mesh = verified_manifest()[study.SEGMENT]["meshes"]["fine"]
            bring(remap_cache, mesh["key"]+"/", mesh["sha256"], fetch)
            bring(remap_cache, "", self.case["grid"], fetch)
            may = (remap_cache/next(iter(self.case["grid"]))).parent
            self.grids = detail.grid(remap_cache/mesh["key"]), detail.grid(may)
            for g,k in zip(self.grids, ("shape_fine", "shape_other")):
                require(list(g.shape[:2]) == self.case[k], "Wrong mesh shape")

    def __call__(self, name, images, target, results):
        if name not in SHIFTS:
            return
        start = results["start"]
        require(name not in self.rows and start == self.lock["sites"][name]["start"]
                and tuple(results["shift"]) == SHIFTS[name], "Changed field or fit")
        first = (np.arange(640)[:,None]+start+self.case["offset"])*detail.STEP
        require(np.array_equal(np.floor(first), np.floor(first.astype("f"))),
                "Native rounding changes a March mesh cell")
        second = (first+.5)*self.case["shape_other"]/self.case["shape_fine"]-.5
        raw = [crop(images[k]) for k in ("fresh", *ARCHIVE)]
        signal = band(np.stack(raw))
        a = signal[0]
        r = residual(images,a)
        if self.grids:
            latent = [smooth(images["fresh"],.16), smooth(images["cubic"],.128124)]
            march = band(remap(place(self.grids[0],first,(0,0)), latent))
        row = self.rows[name] = dict(start=start, shift=results["shift"])
        for mode,shift in (("zero",(0,0)), ("fitted",SHIFTS[name])):
            t = crop(target,shift)
            b = band(t)
            den = np.linalg.norm(a)*np.linalg.norm(b)
            whole = compare([*signal,b])
            whole.update(residual=float((r@b)/den), retained=float((r@r)/(a@a)))
            rect = cells(first,second,shift)
            require(rect, "No mesh cell interiors")
            stack = np.stack([*raw,t])
            pooled = np.concatenate([band(stack[:,y,x]) for y,x in rect], axis=1)
            inner = compare(pooled)
            pixels = sum((y.stop-y.start)*(x.stop-x.start) for y,x in rect)
            inner.update(pixels=int(pixels), rects=len(rect), modes=pooled.shape[1])
            row[mode] = dict(whole=whole, interior=inner)
            if self.grids:
                may = band(remap(place(self.grids[1],second,shift,True), latent))
                for key,u,v in zip(("march16","cubic128"), march, may):
                    # Cauchy bound applies only to these two simulated signals.
                    x = float(np.linalg.norm(u)/np.linalg.norm(a))
                    y = float(np.linalg.norm(v)/np.linalg.norm(b))
                    row[mode][key] = dict(shared=float((u@v)/den), bound=x*y,
                                          march_ratio=x, may_ratio=y)

    def report(self):
        require(self.rows.keys() == SHIFTS.keys(), "Need all 13 separated fields")
        out = {}
        for mode in ("zero","fitted"):
            out[mode] = {}
            for test in self.rows["01"][mode]:
                rows = {k:v[mode][test] for k,v in self.rows.items()}
                keys = rows["01"]
                avg = {k:float(np.mean([r[k] for r in rows.values()])) for k in keys}
                if "shared" in avg:
                    avg["mean_abs"] = float(np.mean([abs(r["shared"]) for r in rows.values()]))
                if "pixels" in avg:
                    avg["total_pixels"] = sum(r["pixels"] for r in rows.values())
                if "delta" in avg:
                    avg["loss_or_tie"] = [k for k,r in rows.items() if r["delta"] <= 0]
                    avg["nonpositive"] = [k for k,r in rows.items() if r["fresh"] <= 0]
                out[mode][test] = avg
        return dict(role="Post hoc single-chart CT controls", segment=study.SEGMENT,
                    inputs=study.LOCK, summary=out, fields=self.rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("tiff", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", help="Download missing pinned inputs into the cache")
    p.add_argument("--remap", action="store_true", help="Also test two shared smooth fields")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Use a new report")
    visit = Spectrum(args.cache if args.remap else None, fetch=args.fetch)
    study.run(args.study, args.tiff, args.maps, args.cache, fetch=args.fetch, visit=visit)
    report = visit.report()
    write_json(args.output,report)
    print(report["summary"])
