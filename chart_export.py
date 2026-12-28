"""Assemble complete March charts in their native 2.399 µm raster.

All contributors are blended before applying the context mask. The full-chart
context check is local. It does not impose the between-surface distance test
used on the two smaller CPU products. A zero outside mask.tif is a placeholder.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from assemble import HANN, save_image
import canonical
from chart_geometry import PITCH, footprints, read, starts, union
from chart_scores import HERE, job_record, load_row, pins, read_json, row_path
from restore import verified_manifest, write_json
from windows import require, sha, stamp

GEOMETRY = "56563218e710cf904324ba440e47bc8bf1c7c95c9880ef2ac8ac8c581a532b32"
FLOOR = np.float32(1e-6)


def reference(sid):
    data = (HERE / "evidence" / "chart-geometry.json").read_bytes()
    require(sha(data) == GEOMETRY, "Unexpected chart geometry table")
    return json.loads(data)[sid]


def check_job(job, sid, expected):
    engine = job["engine"]
    require(job == job_record(sid, expected, engine), "Wrong chart or block references")
    fixed = dict(model=canonical.SHA256, villa=canonical.VILLA, steps=[23,85],
                 dtype="float32", batch=1, tile=256, stride=128, clip=200,
                 order="forward after flip", grid="append last start", post="cpu",
                 code={k:canonical.file_hash(HERE/k) for k in (
                     "canonical.py","chart_scores.py","chart_geometry.py")})
    require(all(engine[k] == v for k,v in fixed.items()), "Wrong model or recipe")
    require(engine["device"] in ("cpu","cuda") and engine["threads"] > 0
            and engine["torch"] and engine["numpy"], "Missing engine settings")
    if engine["device"] == "cuda":
        require(engine["gpu"] and engine["cuda"] and engine["cudnn"]
                and engine["deterministic"] is True and engine["tf32"] is False,
                "Unexpected accelerator settings")


def read_rows(directory, job, receipt):
    depth,h,w = job["shape"]
    fingerprint = stamp(job)
    ys = starts(h)
    require(depth == 109 and receipt["job"] == fingerprint
            and set(receipt["rows"]) == {str(y) for y in ys}, "Incomplete chart")
    files = {"job.json","complete.json"} | {row_path(directory,y).name for y in ys}
    require({p.name for p in directory.iterdir()} == files and
            all(p.is_file() and not p.is_symlink() for p in directory.iterdir()),
            "Unexpected files in the checkpoint directory")
    total = 0
    for y in ys:
        data = load_row(row_path(directory,y),fingerprint,y,w,
                        expected=receipt["rows"][str(y)])
        x,p,live,c = data[:4]
        total += len(x)
        yield y,x,p,live,c
    require(total == receipt["windows"] and read_json(directory/"job.json")==job and
            read_json(directory/"complete.json")==receipt,"Changed chart receipt")


def blend(shape, rows):
    """Combine the full 256-pixel windows, including short terminal strides."""
    h,w = shape
    num = np.zeros(shape,np.float32)
    den = np.zeros_like(num)
    signal = np.zeros(shape,bool)
    center = np.zeros(shape,np.uint8)
    keys = starts(h)
    end = count = 0
    for (y,x,p,valid,c),target in zip(rows,keys,strict=True):
        require(y == target and y <= end, "Incorrect row order")
        n = end-y
        sl = np.s_[y:y+256,:]
        require(np.array_equal(signal[y:end],valid[:n])
                and np.array_equal(center[y:end],c[:n]),"Inconsistent overlapping strips")
        signal[sl] = valid
        center[sl] = c
        end = y+256
        count += len(x)
        for col,prob in zip(x,p,strict=True):
            crop = np.s_[y:end,col:col+256]
            used = signal[crop]
            num[crop] += prob * HANN * used
            den[crop] += HANN * used
    require(end==h and count>0, "Empty or incomplete chart")
    return num,den,signal,center


def screen(num, den, signal, mesh, bend):
    require(signal.shape == mesh.shape == bend.shape == num.shape == den.shape,
            "Mismatched geometry")
    require(not np.any(signal & ~mesh), "CT signal beyond the calibrated mesh")
    live = signal & mesh
    support = live & (den >= FLOOR)
    require(np.any(support) and np.isfinite(num).all(), "Missing or nonfinite predictions")
    # Include the entire context of every window touching the pixel. This also
    # excludes zero-weight endpoints and windows with any unsupported inputs.
    missing = footprints(live) != 256**2
    risky = footprints(bend > 0) > 0
    context = support & ~union(mesh.shape, missing | risky)
    stats = dict(mesh=int(mesh.sum()), no_slab_signal=int((mesh & ~signal).sum()),
                 supported=int(support.sum()), context=int(context.sum()),
                 underweight=int((live & ~support).sum()),
                 min_weight=float(np.min(den,where=live,initial=np.inf)),
                 max_weight=float(den.max()), touch_bend=int(risky.sum()),
                 complete_windows=int((~(missing | risky)).sum()),
                 windows=int(np.count_nonzero(footprints(live))))
    np.maximum(den,FLOOR,out=den)
    np.divide(num,den,out=num)
    np.clip(num,0,1,out=num)
    num[~support] = 0
    return num,support,context,stats


def registration(sid, shape):
    knots = np.array(verified_manifest()[sid]["grid_rc"])
    require(np.array_equal(shape,np.floor(knots/PITCH+.5)),"Unexpected chart dimensions")
    offset = np.asarray(knots/(2*PITCH),np.float32).astype(float)-(np.asarray(shape)-1)*.5
    k = PITCH / (2.399/187.24)
    return dict(segment=sid, origin_yx=[0,0], full_yx=list(shape), shape_yx=list(shape),
                knots_yx=knots.tolist(), step=PITCH, offset_yx=offset.tolist(),
                nominal_um_per_pixel=2.399, center_plane=54, normal="flipped",
                raster="zero-based, unrotated", transform="knot_yx = (native_yx + offset_yx) * step",
                pixel_to_uv=[[k,0.0,float(offset[1]*k)],[0.0,k,float(offset[0]*k)]],
                pixel_to_uv_order="XY pixel centers to UV of corrected mesh")


def images(prob, support, context, center, bend):
    yield "probability.tif",prob
    yield "score.tif",(prob*255).astype("u1")
    yield "mask.tif",support.astype("u1")*255
    yield "context.tif",context.astype("u1")*255
    yield "center.tif",center
    yield "bend.tif",bend


def save(directory, record, arrays, complete=None):
    require(not directory.exists(), "Use a fresh output directory")
    directory.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        sub = Path(temp)/"maps"
        sub.mkdir()
        record["files"] = {name:save_image(sub/name,a) for name,a in arrays}
        if complete is not None:
            require(stamp(complete)==record["receipt"],"Mismatched completion data")
            write_json(sub/"complete.json",complete)
        write_json(sub/"registration.json",record)
        require(not directory.exists(),"Output directory appeared")
        sub.rename(directory)


def export(sid, source, geometry, dest):
    require(not dest.exists() and not dest.resolve().is_relative_to(source.resolve()),
            "Use a new directory outside the checkpoints")
    expected = pins(sid,"fine")
    job = read_json(source/"job.json")
    check_job(job,sid,expected)
    complete = read_json(source/"complete.json")
    shape = job["shape"][1:]
    record = registration(sid,shape)
    ref = reference(sid)
    mesh,bend = read(geometry,sid,ref)
    arrays = blend(shape,read_rows(source,job,complete))
    center = arrays[-1]
    prob,support,context,stats = screen(*arrays[:3],mesh,bend)
    require(stats["windows"] == complete["windows"] and
            stats["supported"] <= ref["eligible"] and stats["context"] <= ref["complete"],
            "Unexpected support counts")
    record.update(format="PHerc0814 chart 1", job=job, receipt=stamp(complete),
                  assembly=canonical.file_hash(__file__), blend=canonical.file_hash(HERE/"assemble.py"),
                  geometry=ref, counts=stats, raw_support="any nonzero in [23,85) and a complete mesh cell",
                  signal="probability is FP32, display code is floor(255 * FP32 score)",
                  mask="255 where raw support and normalized Hann weight >= 1e-6. Ignore other scores.",
                  context="255 on supported sites if every overlapping window is fully supported and bend-free",
                  center="Raw March CT plane 54, including outside context",
                  bend="1 normal test, 2 base cross-product test, 3 both, 4 undefined. Zero means no flag or absent.",
                  scope="Local context only. Charts overlap. No inter-surface separation or text claim.")
    save(dest,record,images(prob,support,context,center,bend),complete)
    print(sid,stats,flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment",choices=verified_manifest())
    parser.add_argument("--rows",required=True,type=Path,help="Directory from chart_scores.py")
    parser.add_argument("--geometry",required=True,type=Path,help="Geometry NPZ from chart_geometry.py")
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    export(args.segment,args.rows,args.geometry,args.output)


if __name__=="__main__":
    main()
