"""Locate a fine CT crop on its two original scanner grids.

The example and full chart share a global pixel lattice. Match the renderer's
cell selection, then evaluate the bilinear surface in double precision. This
is a geometric correspondence, not an estimate of local registration error.
"""
import json
from pathlib import Path

import numpy as np
import tifffile

from canonical import file_hash
from restore import GRID_MICRONS, PITCH, verified_manifest
from windows import Plan, require

MARCH = "20260309142202"
AUGUST = "20250804134230"
STEP = float(np.float32(PITCH["fine"]/GRID_MICRONS))


def grid_at(restored, segment, name):
    """Use the verified original XYZ arrays and require the corrected scale."""
    spec = verified_manifest()[segment]
    src = spec["meshes"][name]
    folder = Path(restored)/segment/Path(src["key"]).name
    meta = json.loads((folder/"meta.json").read_bytes())
    require(meta["scale"] == [PITCH[name]/GRID_MICRONS]*2, "Incorrect surface scale")
    fields = []
    for key in ("x.tif", "y.tif", "z.tif"):
        require(file_hash(folder/key) == src["sha256"][key], f"Incorrect {name} {key}")
        fields.append(tifffile.imread(folder/key, maxworkers=1))
    grid = np.stack(fields, axis=-1)
    require(list(grid.shape[:2]) == spec["grid_rc"] and np.isfinite(grid).all()
            and int((grid[...,0]>=0).sum()) == spec["valid_vertices"], "Invalid XYZ grid")
    return grid


def axis(origin, length, offset, count):
    """Global integer pixels to native knot coordinate, cell and domain flag."""
    values = np.arange(int(origin), int(origin)+int(length), dtype=np.float64)
    q = ((values+float(offset))*STEP).astype(np.float32).astype(np.float64)
    # At a final knot the native linear sampler uses the preceding cell.
    index = np.clip(np.floor(q).astype(np.intp), 0, count-2)
    return q, index, (q>=0) & (q<=count-1)


def geometry(grid, start, shape, offset):
    """Require a complete quad even when a corner has zero weight."""
    live = np.all(grid>=0, axis=-1)
    cells = live[:-1,:-1] & live[1:,:-1] & live[:-1,1:] & live[1:,1:]
    y, r, yr = axis(start[0], shape[0], offset[0], live.shape[0])
    x, c, xr = axis(start[1], shape[1], offset[1], live.shape[1])
    valid = cells[np.ix_(r,c)]
    valid &= yr[:,None] & xr[None,:]
    return (y,x), (r,c), valid


def positions(grid, knot, cell, valid):
    result = np.full((*valid.shape,3), np.nan, np.float64)
    # Keep temporary arrays small for wide crops.
    for top in range(0, len(valid), 64):
        v, u = np.nonzero(valid[top:top+64])
        v += top
        r, c = cell[0][v], cell[1][u]
        a, b = (knot[0][v]-r)[:,None], (knot[1][u]-c)[:,None]
        result[v,u] = ((1-a)*((1-b)*grid[r,c] + b*grid[r,c+1])
                       + a*((1-b)*grid[r+1,c] + b*grid[r+1,c+1]))
    return result


def coarse_address(knot, valid, grid_shape):
    """Same knots, nominal August raster. No interpolation across support gaps."""
    address = np.empty((*valid.shape,2),np.float64)
    address[...,0] = 20*knot[0][:,None]-.5
    address[...,1] = 20*knot[1][None,:]-.5
    nearest = np.floor(address+.5).astype(np.int32)
    # Reader support requires a quad starting at floor(pixel / 20).
    inside = valid & np.all((nearest>=0) & (nearest<20*(np.asarray(grid_shape)-1)), axis=-1)
    nearest[~inside] = -1
    address[~valid] = np.nan
    return address, nearest, inside


def _scalar(value, expected):
    """Allow plain values and the zero-dimensional scalars in a saved crop."""
    arr = np.asarray(value)
    require(arr.ndim==0 and isinstance(arr.item(),expected), "Invalid crop identity")
    return arr.item()


def locate(crop, restored):
    seg = _scalar(crop["segment"],str)
    plan = Plan(seg,_scalar(crop["example"],bool))
    return _pair(crop,restored,seg,plan.base,plan.shape,plan.knots,plan.offset,"input_support")


def locate_chart(crop, restored):
    """Match any of the six whole charts to both scan frames."""
    from chart_export import registration, reference

    sid = _scalar(crop["segment"],str)
    require(sid in verified_manifest(), "Unknown chart")
    reg = registration(sid,reference(sid)["shape"])
    require(_scalar(crop["volume"],str)==MARCH and _scalar(crop["example"],bool) is False
            and _scalar(crop["center_plane"],int)==54
            and _scalar(crop["step"],float)==reg["step"]
            and np.array_equal(crop["offset_yx"],reg["offset_yx"])
            and np.array_equal(crop["full_yx"],reg["full_yx"])
            and np.array_equal(crop["shape_yx"],crop["center"].shape)
            and np.array_equal(crop["raster_pixel_to_uv"],reg["pixel_to_uv"]),
            "Wrong chart frame")
    return _pair(crop,restored,sid,np.zeros(2,dtype=int),np.array(reg["shape_yx"]),
                 np.array(reg["knots_yx"]),reg["offset_yx"],"context")


def _pair(crop, restored, seg, base, shape, knots, offset, extra_mask):
    start = np.asarray(crop["start_yx"])
    require(start.shape==(2,) and np.issubdtype(start.dtype,np.integer) and (start>=0).all()
            and np.array_equal(crop["origin_yx"],base)
            and np.array_equal(crop["global_start_yx"],base+start)
            and crop["center"].ndim==2 and all(n>0 for n in crop["center"].shape)
            and np.all(start<=shape-crop["center"].shape), "Crop outside the registered chart")
    fine, coarse = (grid_at(restored, seg, name) for name in ("fine","coarse"))
    require(fine.shape == coarse.shape and np.array_equal(fine.shape[:2],knots)
            and np.array_equal(fine[...,0]>=0, coarse[...,0]>=0), "Unpaired charts")
    knot, cell, valid = geometry(fine, crop["global_start_yx"], crop["center"].shape, offset)
    for mask in (crop[extra_mask],crop["valid"]):
        require(mask.shape == valid.shape and mask.dtype==bool and not mask[~valid].any(),
                "Mask outside the mesh")
    address, nearest, inside = coarse_address(knot, valid, knots)
    return dict(march_volume=MARCH, august_volume=AUGUST, xyz_valid=valid,
                march_xyz=positions(fine, knot, cell, valid),
                august_xyz=positions(coarse, knot, cell, valid),
                august_yx=address, august_nearest_yx=nearest, august_in_grid=inside)


def section(crop, ct):
    """Raw 65-square March XY section through the middle pixel's nearest voxel."""
    from oracle import linear_ct
    from render import specification

    at = tuple(np.array(crop["center"].shape)//2)
    require(crop["xyz_valid"][at], "Middle pixel outside the mesh")
    point = crop["march_xyz"][at]
    origin = np.floor(point+.5).astype(np.int64)-[32,32,0]
    yy,xx = np.indices((65,65))
    xyz = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size, np.int64)))+origin
    mode = "example" if _scalar(crop["example"],bool) else "fine"
    _,_,scan,pins,_ = specification(_scalar(crop["segment"],str), mode)
    require(MARCH in scan, "Expected March scan")
    try:
        # Even zero-weight neighbors are checked. Never fall back to fill.
        values, _ = linear_ct(np.vstack((point,xyz)), Path(ct), pins, progress=0)
    except (KeyError, FileNotFoundError) as err:
        raise ValueError(f"Outside the verified CT cache for this section: {err}") from err
    require(abs(values[0]-float(crop["center"][at])) <= 1, "Raw CT disagrees with plane 54")
    require(np.all(values[1:] == values[1:].astype("u1")), "Noninteger scanner samples")
    return dict(section_xy=values[1:].astype("u1").reshape(65,65),
                section_origin_xyz=origin, section_at_yx=np.array(at), section_sample=values[0])


def _read_pair(restored, segment, maps):
    """Reuse the registration, model, phase and pixel checks for native import."""
    from to_store import entries, channels
    require(restored is not None and len(maps)==2, "Supply the restored pair and both Reader folders")
    decoded = {}
    channels(entries(Path(restored),[segment]),list(map(Path,maps)),decoded=decoded)
    require(set(decoded)=={(segment,28),(segment,29)}, "Expected both depth phases")
    return decoded


def reader(crop, store=None, *, maps=None, restored=None):
    """Sample both August phases. Supply a native store or two reader.py outputs."""
    require((store is None)!=(maps is None), "Choose a single Reader source")
    seg = _scalar(crop["segment"],str)
    sel = crop["august_in_grid"]
    require(sel.any(), "No corresponding August pixel")
    indices = crop["august_nearest_yx"][sel]
    base = indices.min(0)
    size = indices.max(0)-base+1
    box = tuple(map(int, np.r_[base, size]))
    require(np.issubdtype(indices.dtype,np.integer) and (indices>=0).all(), "Bad August pixel")
    if maps is not None:
        decoded = _read_pair(restored,seg,maps)
    else:
        from read_coarse import read_crop

    out = {}
    for phase in (29,28):
        prob = np.full(sel.shape,np.nan,np.float32)
        if maps is not None:
            data = decoded[seg,phase]
            at = tuple(indices.T)
            require((indices<data["support"].shape).all() and (data["support"][at]==255).all(),
                    "August map and mesh disagree")
            prob[sel] = data["prob"][at].astype("f") / np.float32(65535)
            offset = 0. if phase==29 else 4.681
        else:
            # Both maps share an immutable snapshot. Verify it before the first read.
            tile = read_crop(store, seg, phase, box, check_store=(phase==29))
            at = tuple((indices-base).T)
            require(tile["volume_uuid"] == AUGUST and tile["valid"][at].all(),
                    "August map and mesh disagree")
            prob[sel] = tile["probability"][at]
            offset = tile["offset_um_along_flipped_normal"]
        out[f"reader{phase}"] = prob
        out[f"reader{phase}_offset_um"] = offset
    return out
